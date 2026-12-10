"""Encode a verified `mir.Program` directly into a Wasm32 or Wasm64 `.wasm` binary.

All monomorphization, layout calculation, ARC plans, extern ABI resolution,
zero-size erasure, place addressing, and ARC lifetime placement are settled in
`mir.py`. This module does not import `tir`; it only encodes Wasm bytecode,
ARC glue, externref thunks, liveness-colored shadow frames, and binary sections.
"""

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import mir, vocab
from .excepts import InternalError

__all__ = ["emit"]


#
# Public API
#


def emit(program: mir.Program) -> bytes:
    """Encode a verified `mir.Program` into Wasm32 or Wasm64 binary bytes."""
    return Emitter(program).encode()


#
# Architecture specification, compiled function record, & symbolic Wasm bytecode buffer
#


@dataclass(frozen=True)
class ArchSpec:
    """Architecture-dependent Wasm pointer scalar, sizes, and opcodes."""

    ptr: Literal["i32", "i64"]
    ptr_size: int
    ptr_align_log2: int
    ptr_const_op: int
    ptr_load_op: int
    ptr_store_op: int
    ptr_add: int
    ptr_sub: int
    ptr_mul: int
    ptr_lt_u: int
    ptr_ge_u: int
    mem_flags: int


@dataclass(frozen=True)
class CompiledFunc:
    name: str
    params: tuple[mir.ValType, ...]
    result: mir.ValType | None
    extra_locals: tuple[mir.ValType, ...] = ()
    parts: tuple[bytes | str, ...] = ()
    link_name: str | None = None
    export: str | None = None


@dataclass
class CodeBuf:
    """Accumulates Wasm bytecode with symbolic function-call relocations."""

    arch: ArchSpec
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

    def load_ptr(self, offset: int = 0) -> None:
        self.code.extend(
            bytes((self.arch.ptr_load_op, self.arch.ptr_align_log2)) + uleb(offset)
        )

    def store_ptr(self, offset: int = 0) -> None:
        self.code.extend(
            bytes((self.arch.ptr_store_op, self.arch.ptr_align_log2)) + uleb(offset)
        )

    def load_prim(self, prim: vocab.PrimitiveType, offset: int = 0) -> None:
        if prim == "USize":
            self.load_ptr(offset)
            return
        load_op, _, align_log2 = PRIM_MEM[prim]
        self.code.extend(bytes((load_op, align_log2)) + uleb(offset))

    def store_prim(self, prim: vocab.PrimitiveType, offset: int = 0) -> None:
        if prim == "USize":
            self.store_ptr(offset)
            return
        _, store_op, align_log2 = PRIM_MEM[prim]
        self.code.extend(bytes((store_op, align_log2)) + uleb(offset))

    def i32_const(self, value: int) -> None:
        n = value & 0xFFFFFFFF
        if n >= 0x80000000:
            n -= 0x100000000
        self.code.append(0x41)
        self.code.extend(sleb(n))

    def ptr_const(self, value: int) -> None:
        self.const(self.arch.ptr, value)

    def const(self, valtype: mir.ValType, value: int | float) -> None:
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
                raise InternalError("cannot emit numeric constant for externref")

    def block(self, result: mir.ValType | None = None) -> None:
        self.code.append(0x02)
        self.code.extend(encode_blocktype(result))

    def loop(self, result: mir.ValType | None = None) -> None:
        self.code.append(0x03)
        self.code.extend(encode_blocktype(result))

    def if_(self, result: mir.ValType | None = None) -> None:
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

    def mem_fill(self) -> None:
        self.code.extend(b"\xfc\x0b\x00")

    def table_get(self, table: int) -> None:
        self.code.append(0x25)
        self.code.extend(uleb(table))

    def table_set(self, table: int) -> None:
        self.code.append(0x26)
        self.code.extend(uleb(table))

    def table_grow(self, table: int) -> None:
        self.code.extend(b"\xfc\x0f" + uleb(table))

    def table_size(self, table: int) -> None:
        self.code.extend(b"\xfc\x10" + uleb(table))

    def ref_null_extern(self) -> None:
        self.code.extend(b"\xd0\x6f")

    def ref_is_null(self) -> None:
        self.code.append(0xD1)

    def load_ptr_at(self, base: int, offset: int = 0) -> None:
        self.local_get(base)
        self.load_ptr(offset)

    def load_ptr_into(self, dst: int, base: int, offset: int = 0) -> None:
        self.load_ptr_at(base, offset)
        self.local_set(dst)

    def store_ptr_at(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.local_get(val)
        self.store_ptr(offset)

    def store_ptr_const(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.ptr_const(val)
        self.store_ptr(offset)

    def store_ptr_words(self, base: int, *vals: int) -> None:
        for i, val in enumerate(vals):
            self.store_ptr_at(base, val, i * self.arch.ptr_size)

    def load_i32_into(self, dst: int, base: int, offset: int = 0) -> None:
        self.local_get(base)
        self.load_i32(offset)
        self.local_set(dst)

    def store_i32_const(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.i32_const(val)
        self.store_i32(offset)

    def push_ptr_offset(self, base: int, offset: int = 0) -> None:
        self.local_get(base)
        if offset != 0:
            self.ptr_const(offset)
            self.op(self.arch.ptr_add)

    def add_ptr_const(self, dst: int, base: int, delta: int) -> None:
        self.push_ptr_offset(base, delta)
        self.local_set(dst)

    def add_i32_const(self, dst: int, base: int, delta: int) -> None:
        self.local_get(base)
        self.i32_const(delta)
        self.op(OP_I32_ADD)
        self.local_set(dst)

    def call_local(self, name: str, arg: int) -> None:
        self.local_get(arg)
        self.call(name)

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
# Program encoder (`mir.Program -> bytes`)
#


@dataclass
class Emitter:
    program: mir.Program
    data_buf: bytearray = field(default_factory=bytearray)
    data_index: dict[tuple[int, bytes], int] = field(default_factory=dict)
    arc_helpers: dict[tuple[mir.ArcPlan, bool], str] = field(default_factory=dict)
    drop_fns: dict[mir.ArcPlan, int] = field(default_factory=dict)
    span_drop_fns: dict[tuple[int, int, mir.ArcPlan], int] = field(default_factory=dict)
    drop_table: list[str] = field(default_factory=list)
    has_extern_box: bool = False
    imports: list[CompiledFunc] = field(default_factory=list)
    defined: list[CompiledFunc] = field(default_factory=list)
    callee_sigs: dict[str, tuple[bool, bool]] = field(default_factory=dict)

    @property
    def arch(self) -> ArchSpec:
        return ARCHS[self.program.arch]

    def encode(self) -> bytes:
        for fn in self.program.functions:
            self.callee_sigs[fn.name] = (
                fn.ret_slot is not None,
                fn.result_scalar is not None,
            )
        for intr in self.program.intrinsics:
            self.callee_sigs[intr.name] = (
                intr.returns_aggregate,
                intr.result is not None,
            )
        for ext in self.program.externs:
            self.callee_sigs[ext.name] = (
                ext.returns_aggregate,
                isinstance(ext.result, mir.ExternDirect),
            )
        for intr in self.program.intrinsics:
            self._emit_intrinsic(intr)
        for ext in self.program.externs:
            self._emit_extern(ext)
        for fn in self.program.functions:
            self.defined.append(FnEncoder(emitter=self, fn=fn).encode())
        self._emit_global_exports()
        return self._encode_module()

    def constant(self, content: bytes, align: int = 1) -> int:
        key = (align, content)
        if key not in self.data_index:
            pad = mir.align_up(DATA_START + len(self.data_buf), align) - (
                DATA_START + len(self.data_buf)
            )
            if pad:
                self.data_buf.extend(b"\x00" * pad)
            addr = DATA_START + len(self.data_buf)
            self.data_index[key] = addr
            self.data_buf.extend(content)
        return self.data_index[key]

    def _emit_global_exports(self) -> None:
        for name, global_idx in (
            ("volute_heap_base", GLOBAL_HEAP_BASE),
            ("volute_heap_end", GLOBAL_HEAP_END),
            ("volute_type_names", GLOBAL_TYPE_NAMES),
        ):
            b = CodeBuf(self.arch)
            b.global_get(global_idx)
            b.end()
            self.defined.append(
                CompiledFunc(name, (), self.arch.ptr, (), b.finish(), export=name)
            )

    def _emit_intrinsic(self, intr: mir.IntrinsicFunc) -> None:
        params = (
            (self.arch.ptr, *intr.params) if intr.returns_aggregate else intr.params
        )
        match intr.link_name:
            case "span_drop_fn":
                assert intr.span_drop is not None
                idx = self.span_drop_fn_index(*intr.span_drop)
                parts: tuple[bytes | str, ...] = (b"\x41" + sleb(idx) + b"\x0b",)
            case "store2":
                b = CodeBuf(self.arch)
                b.store_ptr_words(0, 1, 2)
                b.end()
                parts = b.finish()
            case "store3":
                b = CodeBuf(self.arch)
                b.store_ptr_words(0, 1, 2, 3)
                b.end()
                parts = b.finish()
            case _:
                parts = (INTRINSICS[intr.link_name],)
        self.defined.append(CompiledFunc(intr.name, params, intr.result, (), parts))

    def _emit_extern(self, ext: mir.ExternFunc) -> None:
        params: list[mir.ValType] = [self.arch.ptr] if ext.returns_aggregate else []
        for abi in ext.params:
            params.append(
                abi.valtype if isinstance(abi, mir.ExternDirect) else self.arch.ptr
            )
        res = ext.result.valtype if isinstance(ext.result, mir.ExternDirect) else None
        needs_thunk = any(
            not isinstance(p, mir.ExternDirect) for p in ext.params
        ) or isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        if not needs_thunk:
            self.imports.append(
                CompiledFunc(ext.name, tuple(params), res, link_name=ext.link_name)
            )
            return
        self._emit_extern_thunk(ext, tuple(params), res)

    def _emit_extern_thunk(
        self,
        ext: mir.ExternFunc,
        params: tuple[mir.ValType, ...],
        res: mir.ValType | None,
    ) -> None:
        returns_ref = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        pass_ret_ptr = ext.returns_aggregate and not returns_ref
        raw_params: list[mir.ValType] = [self.arch.ptr] if pass_ret_ptr else []
        for abi in ext.params:
            raw_params.append(
                abi.valtype if isinstance(abi, mir.ExternDirect) else "externref"
            )
        raw_result: mir.ValType | None = "externref" if returns_ref else res
        raw_name = f"__extern_import.{ext.name}"
        self.imports.append(
            CompiledFunc(
                raw_name, tuple(raw_params), raw_result, link_name=ext.link_name
            )
        )

        b = CodeBuf(self.arch)
        extra_locals: list[mir.ValType] = []
        if pass_ret_ptr:
            b.local_get(0)
        start_idx = 1 if ext.returns_aggregate else 0
        for offset, abi in enumerate(ext.params):
            p_idx = start_idx + offset
            match abi:
                case mir.ExternDirect():
                    b.local_get(p_idx)
                case mir.ExternRef():
                    b.local_get(p_idx)
                    b.load_ptr(0)
                    b.load_i32(mir.ARC_HEADER_SIZE)
                    b.table_get(TABLE_EXTERN)
                case mir.ExternOptionRef(val_offset=val_off):
                    b.local_get(p_idx)
                    b.load_i32(0)
                    b.if_("externref")
                    b.local_get(p_idx)
                    b.load_ptr(val_off)
                    b.load_i32(mir.ARC_HEADER_SIZE)
                    b.table_get(TABLE_EXTERN)
                    b.else_()
                    b.ref_null_extern()
                    b.end()
        b.call(raw_name)
        match ext.result:
            case mir.ExternRef(type_id=type_id):
                box_fn = self._ensure_extern_box()
                ref_loc = len(params)
                extra_locals.append("externref")
                b.local_tee(ref_loc)
                b.ref_is_null()
                b.trap_if()
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(type_id)
                b.call(box_fn)
                b.store_ptr(0)
            case mir.ExternOptionRef(type_id=type_id, val_offset=val_off):
                box_fn = self._ensure_extern_box()
                ref_loc = len(params)
                extra_locals.append("externref")
                b.local_tee(ref_loc)
                b.ref_is_null()
                b.if_()
                b.store_i32_const(0, 0, 0)
                b.else_()
                b.store_i32_const(0, 1, 0)
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(type_id)
                b.call(box_fn)
                b.store_ptr(val_off)
                b.end()
            case _:
                pass
        b.end()
        self.defined.append(
            CompiledFunc(ext.name, params, res, tuple(extra_locals), b.finish())
        )

    def arc_helper(self, plan: mir.ArcPlan, *, retain: bool) -> str:
        """Emit and cache `__retain.<n>(ptr)` or `__drop.<n>(ptr)` by structural `ArcPlan`."""
        key = (plan, retain)
        if key in self.arc_helpers:
            return self.arc_helpers[key]
        prefix = "__retain" if retain else "__drop"
        fn_name = f"{prefix}.{len(self.arc_helpers)}"
        self.arc_helpers[key] = fn_name
        buf = CodeBuf(self.arch)
        extra: list[mir.ValType] = []
        emit_arc_body(self, buf, extra, 1, plan, 0, retain=retain)
        buf.end()
        self.defined.append(
            CompiledFunc(fn_name, (self.arch.ptr,), None, tuple(extra), buf.finish())
        )
        return fn_name

    def drop_fn_index(self, plan: mir.ArcPlan | None) -> int:
        """Return table index of `drop(ptr)` for `plan`, or 0 if no inner ARC."""
        if plan is None:
            return 0
        if plan in self.drop_fns:
            return self.drop_fns[plan]
        idx = len(self.drop_table) + 1
        self.drop_fns[plan] = idx
        self.drop_table.append(self.arc_helper(plan, retain=False))
        return idx

    def span_drop_fn_index(
        self, elem_align: int, elem_stride: int, elem_plan: mir.ArcPlan
    ) -> int:
        """Return table index of `__drop_span.<n>(base)`."""
        key = (elem_align, elem_stride, elem_plan)
        if key in self.span_drop_fns:
            return self.span_drop_fns[key]
        fn_name = f"__drop_span.{len(self.span_drop_fns)}"
        idx = len(self.drop_table) + 1
        self.span_drop_fns[key] = idx
        self.drop_table.append(fn_name)
        buf = CodeBuf(self.arch)
        extra: list[mir.ValType] = []

        def alloc(vt: mir.ValType) -> int:
            loc = 1 + len(extra)
            extra.append(vt)
            return loc

        count_loc = alloc(self.arch.ptr)
        prefix = max(self.arch.ptr_size, elem_align)
        buf.load_ptr_into(count_loc, 0, 0)
        emit_arc_loop(
            self,
            buf,
            alloc,
            base=0,
            start_offset=prefix,
            push_count=lambda: buf.local_get(count_loc),
            stride=elem_stride,
            element=elem_plan,
            retain=False,
        )
        buf.end()
        self.defined.append(
            CompiledFunc(fn_name, (self.arch.ptr,), None, tuple(extra), buf.finish())
        )
        return idx

    def _ensure_extern_box(self) -> str:
        if self.has_extern_box:
            return FN_EXTERN_BOX
        self.has_extern_box = True
        drop_idx = len(self.drop_table) + 1
        self.drop_table.append(FN_EXTERN_DROP)

        d = CodeBuf(self.arch)
        d.local_get(0)
        d.load_i32(0)
        d.local_tee(1)
        d.ref_null_extern()
        d.table_set(TABLE_EXTERN)
        d.local_get(1)
        d.global_set(GLOBAL_EXTERN_HINT)
        d.end()
        self.defined.append(
            CompiledFunc(FN_EXTERN_DROP, (self.arch.ptr,), None, ("i32",), d.finish())
        )

        # (ref: externref, type_id: i32) -> ctrl: ptr
        # locals: 0=ref, 1=type_id, 2=slot, 3=size, 4=ctrl
        b = CodeBuf(self.arch)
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
        b.add_i32_const(2, 2, 1)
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

        b.ptr_const(4)
        b.ptr_const(4)
        b.i32_const(drop_idx)
        b.local_get(1)
        b.call(FN_ARC_ALLOC)
        b.local_tee(4)
        b.local_get(2)
        b.store_i32(mir.ARC_HEADER_SIZE)
        b.local_get(4)
        b.end()
        self.defined.append(
            CompiledFunc(
                FN_EXTERN_BOX,
                ("externref", "i32"),
                self.arch.ptr,
                ("i32", "i32", self.arch.ptr),
                b.finish(),
            )
        )
        return FN_EXTERN_BOX

    def _encode_module(self) -> bytes:
        name_ptrs = [
            (self.constant(raw), len(raw))
            for n in self.program.type_names
            for raw in (n.encode("utf-8"),)
        ]
        pad = mir.align_up(DATA_START + len(self.data_buf), 4) - (
            DATA_START + len(self.data_buf)
        )
        self.data_buf.extend(b"\x00" * pad)
        type_names_addr = DATA_START + len(self.data_buf)
        self.data_buf.extend(struct.pack("<I", len(name_ptrs)))
        for ptr, length in name_ptrs:
            self.data_buf.extend(struct.pack("<II", ptr, length))

        stack_base = mir.align_up(DATA_START + len(self.data_buf), 16)
        heap_base = stack_base + STACK_SIZE
        initial_pages = (heap_base + 65535) // 65536 + 1

        all_funcs = (*self.imports, *self.defined)
        func_index = {f.name: i for i, f in enumerate(all_funcs)}

        drop_sig: tuple[tuple[mir.ValType, ...], mir.ValType | None] = (
            (self.arch.ptr,),
            None,
        )
        sigs: list[tuple[tuple[mir.ValType, ...], mir.ValType | None]] = [drop_sig]
        sig_index: dict[tuple[tuple[mir.ValType, ...], mir.ValType | None], int] = {
            drop_sig: DROP_SIG_INDEX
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
        out.extend(
            section(5, vec([bytes((self.arch.mem_flags,)) + uleb(initial_pages)]))
        )
        globals_list: tuple[tuple[mir.ValType, bool, int], ...] = (
            (self.arch.ptr, True, heap_base),  # 0: $sp
            (self.arch.ptr, True, heap_base),  # 1: $heap_end
            (self.arch.ptr, True, 0),  # 2: $free_head
            (self.arch.ptr, False, stack_base),  # 3: $stack_base
            (self.arch.ptr, False, heap_base),  # 4: $heap_base
            (self.arch.ptr, False, type_names_addr),  # 5: $type_names
            ("i32", True, 1),  # 6: $extern_hint
        )
        out.extend(
            section(
                6,
                vec(
                    [
                        SCALAR_BYTES[vt]
                        + (b"\x01" if mut else b"\x00")
                        + (b"\x41" if vt == "i32" else b"\x42")
                        + sleb(init)
                        + b"\x0b"
                        for vt, mut, init in globals_list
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
                b"\x00"
                + bytes((self.arch.ptr_const_op,))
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
# Straight-line MIR function encoder with liveness-colored shadow stack frames
#


@dataclass
class FnEncoder:
    emitter: Emitter
    fn: mir.Function
    wasm_locals: dict[int, int] = field(default_factory=dict)
    param_types: list[mir.ValType] = field(default_factory=list)
    extra_locals: list[mir.ValType] = field(default_factory=list)
    slot_offsets: dict[int, int] = field(default_factory=dict)
    frame_size: int = 0
    fp_local: int | None = None
    buf: CodeBuf = field(init=False)
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.buf = CodeBuf(self.emitter.arch)

    @property
    def arch(self) -> ArchSpec:
        return self.emitter.arch

    def alloc_extra(self, vt: mir.ValType) -> int:
        idx = len(self.param_types) + len(self.extra_locals)
        self.extra_locals.append(vt)
        return idx

    def _mem_base(self, lid: int, extra: int = 0) -> tuple[int, int]:
        """Return `(wasm_base_local, total_byte_offset)` for a `slot`, `arc`, or `addr`."""
        if lid in self.slot_offsets:
            assert self.fp_local is not None
            return self.fp_local, self.slot_offsets[lid] + extra
        decl = self.fn.locals[lid]
        if decl.storage == "arc":
            header = max(mir.ARC_HEADER_SIZE, decl.layout.align)
            return self.wasm_locals[lid], header + extra
        return self.wasm_locals[lid], extra

    def _push_addr(self, lid: int, extra: int = 0) -> None:
        base, off = self._mem_base(lid, extra)
        self.buf.push_ptr_offset(base, off)

    def encode(self) -> CompiledFunc:
        param_set = set(self.fn.param_locals)
        if self.fn.ret_slot is not None:
            self.wasm_locals[self.fn.ret_slot] = 0
            self.param_types.append(self.arch.ptr)
        for pid in self.fn.param_locals:
            decl = self.fn.locals[pid]
            self.wasm_locals[pid] = len(self.param_types)
            self.param_types.append(decl.layout.scalar or self.arch.ptr)

        self.slot_offsets, self.frame_size = assign_frame_slots(self.fn, param_set)
        if self.frame_size > 0:
            self.fp_local = self.alloc_extra(self.arch.ptr)

        for decl in self.fn.locals:
            if decl.id in param_set or decl.id == self.fn.ret_slot:
                continue
            match decl.storage:
                case "scalar":
                    assert decl.layout.scalar is not None
                    self.wasm_locals[decl.id] = self.alloc_extra(decl.layout.scalar)
                case "addr" | "arc":
                    self.wasm_locals[decl.id] = self.alloc_extra(self.arch.ptr)
                case "slot":
                    pass

        self._emit_stmts(self.fn.body)
        parts = self._finalize_frame()
        return CompiledFunc(
            name=self.fn.name,
            params=tuple(self.param_types),
            result=self.fn.result_scalar,
            extra_locals=tuple(self.extra_locals),
            parts=parts,
            export=self.fn.export,
        )

    def _finalize_frame(self) -> tuple[bytes | str, ...]:
        self.buf.end()
        body = self.buf.finish()
        if self.frame_size == 0 or self.fp_local is None:
            return body
        aligned = mir.align_up(self.frame_size, 16)
        pro = CodeBuf(self.arch)
        pro.global_get(GLOBAL_SP)
        pro.ptr_const(aligned)
        pro.op(self.arch.ptr_sub)
        pro.local_tee(self.fp_local)
        pro.global_set(GLOBAL_SP)
        pro.local_get(self.fp_local)
        pro.global_get(GLOBAL_STACK_BASE)
        pro.op(self.arch.ptr_lt_u)
        pro.trap_if()
        return (*pro.finish(), *body)

    def _emit_restore_sp(self) -> None:
        if self.frame_size == 0 or self.fp_local is None:
            return
        aligned = mir.align_up(self.frame_size, 16)
        self.buf.push_ptr_offset(self.fp_local, aligned)
        self.buf.global_set(GLOBAL_SP)

    def _emit_stmts(self, stmts: tuple[mir.Stmt, ...]) -> None:
        for stmt in stmts:
            self._emit_stmt(stmt)

    def _emit_stmt(self, stmt: mir.Stmt) -> None:
        w = self.wasm_locals
        locs = self.fn.locals
        match stmt:
            case mir.ConstScalar(dst=dst, value=value):
                vt = locs[dst].layout.scalar
                assert vt is not None
                self.buf.const(vt, int(value) if isinstance(value, bool) else value)
                self.buf.local_set(w[dst])
            case mir.ConstAddr(dst=dst, content=content, align=align):
                addr = self.emitter.constant(content, align=align)
                self.buf.ptr_const(addr)
                self.buf.local_set(w[dst])
            case mir.InitBytes(dst=dst, content=content, align=align):
                self._push_addr(dst)
                if not any(content):
                    self.buf.i32_const(0)
                    self.buf.ptr_const(len(content))
                    self.buf.mem_fill()
                else:
                    addr = self.emitter.constant(content, align=align)
                    self.buf.ptr_const(addr)
                    self.buf.ptr_const(len(content))
                    self.buf.mem_copy()
            case mir.CopyScalar(dst=dst, src=src):
                self.buf.local_get(w[src])
                self.buf.local_set(w[dst])
            case mir.Unary(dst=dst, op=op, operand=op_id):
                lay = locs[op_id].layout
                assert lay.prim is not None and lay.scalar is not None
                self._emit_unary(op, lay.prim, lay.scalar, w[op_id])
                self.buf.local_set(w[dst])
            case mir.Binary(dst=dst, op=op, left=left, right=right):
                lay = locs[left].layout
                assert lay.prim is not None and lay.scalar is not None
                self._emit_binary(op, lay.prim, lay.scalar, w[left], w[right])
                self.buf.local_set(w[dst])
            case mir.Convert(dst=dst, operand=op_id):
                src_lay = locs[op_id].layout
                dst_lay = locs[dst].layout
                assert (
                    src_lay.prim is not None
                    and src_lay.scalar is not None
                    and dst_lay.prim is not None
                    and dst_lay.scalar is not None
                )
                self._emit_convert(
                    src_lay.prim, src_lay.scalar, dst_lay.prim, dst_lay.scalar, w[op_id]
                )
                self.buf.local_set(w[dst])
            case mir.OffsetAddr(dst=dst, base=base, offset=offset):
                self._push_addr(base, offset)
                self.buf.local_set(w[dst])
            case mir.IndexAddr(dst=dst, base=base, index=idx, stride=stride):
                self._push_addr(base)
                self.buf.local_get(w[idx])
                if stride != 1:
                    self.buf.ptr_const(stride)
                    self.buf.op(self.arch.ptr_mul)
                self.buf.op(self.arch.ptr_add)
                self.buf.local_set(w[dst])
            case mir.BoundsCheck(index=idx, limit=limit, const_limit=const_limit):
                self.buf.local_get(w[idx])
                if const_limit:
                    self.buf.ptr_const(limit)
                else:
                    self.buf.local_get(w[limit])
                self.buf.op(self.arch.ptr_ge_u)
                self.buf.trap_if()
            case mir.LoadScalar(dst=dst, addr=addr, offset=offset):
                prim = locs[dst].layout.prim
                assert prim is not None
                base, off = self._mem_base(addr, offset)
                self.buf.local_get(base)
                self.buf.load_prim(prim, off)
                self.buf.local_set(w[dst])
            case mir.StoreScalar(addr=addr, src=src, offset=offset):
                prim = locs[src].layout.prim
                assert prim is not None
                base, off = self._mem_base(addr, offset)
                self.buf.local_get(base)
                self.buf.local_get(w[src])
                self.buf.store_prim(prim, off)
            case mir.CloneMem(dst=dst, src=src):
                lay = locs[dst].layout
                if lay.size > 0:
                    self._push_addr(dst)
                    self._push_addr(src)
                    self.buf.ptr_const(lay.size)
                    self.buf.mem_copy()
                if lay.arc is not None:
                    base, off = self._mem_base(dst)
                    emit_arc_op(self.emitter, self.buf, lay.arc, base, off, retain=True)
            case mir.OverwriteMem(dst_addr=dst_addr, src=src):
                lay = locs[src].layout
                if lay.arc is not None:
                    base, off = self._mem_base(dst_addr)
                    emit_arc_op(
                        self.emitter, self.buf, lay.arc, base, off, retain=False
                    )
                if lay.size > 0:
                    self._push_addr(dst_addr)
                    self._push_addr(src)
                    self.buf.ptr_const(lay.size)
                    self.buf.mem_copy()
            case mir.BoxArc(dst_ctrl=dst_ctrl, src=src, type_id=type_id):
                lay = locs[dst_ctrl].layout
                self.buf.ptr_const(lay.size)
                self.buf.ptr_const(lay.align)
                self.buf.i32_const(self.emitter.drop_fn_index(lay.arc))
                self.buf.i32_const(type_id)
                self.buf.call(FN_ARC_ALLOC)
                self.buf.local_set(w[dst_ctrl])
                if src is not None:
                    header = max(mir.ARC_HEADER_SIZE, lay.align)
                    if lay.prim is not None:
                        self.buf.local_get(w[dst_ctrl])
                        self.buf.local_get(w[src])
                        self.buf.store_prim(lay.prim, header)
                    elif lay.size > 0:
                        self.buf.push_ptr_offset(w[dst_ctrl], header)
                        self._push_addr(src)
                        self.buf.ptr_const(lay.size)
                        self.buf.mem_copy()
            case mir.RetainCtrl(dst_ctrl=dst_ctrl, src_ctrl=src_ctrl):
                self.buf.local_get(w[src_ctrl])
                self.buf.local_tee(w[dst_ctrl])
                self.buf.call(FN_ARC_RETAIN_STRONG)
            case mir.ExtractCtrl(
                dst_ctrl=dst_ctrl, src=src, offset=offset, dst_data=dst_data
            ):
                base, off = self._mem_base(src)
                if dst_data is not None:
                    self.buf.load_ptr_into(w[dst_data], base, off)
                self.buf.load_ptr_into(w[dst_ctrl], base, off + offset)
            case mir.MakeFatPtr(dst=dst, data=data, ctrl=ctrl, length=length):
                base, off = self._mem_base(dst)
                if data is not None:
                    self.buf.store_ptr_at(base, w[data], off)
                else:
                    self.buf.store_ptr_const(base, 0, off)
                ctrl_off = off + self.arch.ptr_size
                if length is not None:
                    self.buf.store_ptr_at(base, w[length], ctrl_off)
                    ctrl_off += self.arch.ptr_size
                if ctrl is not None:
                    self.buf.store_ptr_at(base, w[ctrl], ctrl_off)
                else:
                    self.buf.store_ptr_const(base, 0, ctrl_off)
            case mir.Assemble(dst=dst, tag=tag, fields=fields):
                base, off = self._mem_base(dst)
                if tag is not None:
                    self.buf.store_i32_const(base, tag, off)
                for f_off, val in fields:
                    flay = locs[val].layout
                    if flay.prim is not None:
                        self.buf.local_get(base)
                        self.buf.local_get(w[val])
                        self.buf.store_prim(flay.prim, off + f_off)
                    elif flay.size > 0:
                        self._push_addr(dst, f_off)
                        self._push_addr(val)
                        self.buf.ptr_const(flay.size)
                        self.buf.mem_copy()
            case mir.Drop(local=local):
                decl = locs[local]
                if decl.storage == "arc":
                    self.buf.call_local(FN_ARC_RELEASE_STRONG, w[local])
                else:
                    assert decl.layout.arc is not None
                    base, off = self._mem_base(local)
                    emit_arc_op(
                        self.emitter, self.buf, decl.layout.arc, base, off, retain=False
                    )
            case mir.Call(dst=dst, callee=callee, args=args):
                ret_agg, has_scalar = self.emitter.callee_sigs[callee]
                if ret_agg:
                    assert dst is not None
                    self._push_addr(dst)
                for a in args:
                    if locs[a].storage == "slot":
                        self._push_addr(a)
                    else:
                        self.buf.local_get(w[a])
                self.buf.call(callee)
                if has_scalar:
                    if dst is not None:
                        self.buf.local_set(w[dst])
                    else:
                        self.buf.op(OP_DROP)
            case mir.If(cond=cond, then=then, otherwise=otherwise):
                self.buf.local_get(w[cond])
                self.buf.if_()
                self.labels.append("")
                self._emit_stmts(then)
                self.buf.else_()
                self._emit_stmts(otherwise)
                self.labels.pop()
                self.buf.end()
            case mir.Loop(label=label, body=body):
                self.buf.block()
                self.labels.append(f"{label}.break")
                self.buf.loop()
                self.labels.append(f"{label}.continue")
                self._emit_stmts(body)
                self.buf.br(0)
                self.labels.pop()
                self.buf.end()
                self.labels.pop()
                self.buf.end()
            case mir.Break(label=label):
                self._br(f"{label}.break")
            case mir.Continue(label=label):
                self._br(f"{label}.continue")
            case mir.Return(value=value):
                self._emit_restore_sp()
                if value is not None:
                    self.buf.local_get(w[value])
                self.buf.op(OP_RETURN)
            case mir.Unreachable():
                self.buf.op(OP_UNREACHABLE)

    def _br(self, target: str) -> None:
        depth = (
            len(self.labels)
            - 1
            - next(
                i for i in reversed(range(len(self.labels))) if self.labels[i] == target
            )
        )
        self.buf.br(depth)

    def _emit_unary(
        self,
        op: vocab.UnaryOperator,
        prim: vocab.PrimitiveType,
        v: mir.ValType,
        op_loc: int,
    ) -> None:
        match op:
            case "-" if prim in vocab.FLOATS:
                self.buf.local_get(op_loc)
                self.buf.op(0x8C if v == "f32" else 0x9A)
            case "-":
                self.buf.const(v, 0)
                self.buf.local_get(op_loc)
                self.buf.op(OP_I32_SUB if v == "i32" else 0x7D)
                self._wrap(prim)
            case "~":
                self.buf.local_get(op_loc)
                self.buf.const(v, -1)
                self.buf.op(0x73 if v == "i32" else 0x85)
                self._wrap(prim)
            case "!":
                self.buf.local_get(op_loc)
                self.buf.op(OP_I32_EQZ)

    def _emit_binary(
        self,
        op: vocab.BinaryOperator,
        prim: vocab.PrimitiveType,
        v: mir.ValType,
        left_loc: int,
        right_loc: int,
    ) -> None:
        signed = prim in vocab.SIGNED
        self.buf.local_get(left_loc)
        self.buf.local_get(right_loc)
        if op in ("<<", ">>") and prim in vocab.WIDTHS:
            self.buf.i32_const(vocab.WIDTHS[prim] - 1)
            self.buf.op(0x71)
        self.buf.op(binary_opcode(op, v, signed))
        if op in ("+", "-", "*", "%", "<<", ">>", "&", "|", "^"):
            self._wrap(prim)
        if op == "/" and prim in ("Int8", "Int16"):
            held = self.alloc_extra("i32")
            self.buf.local_tee(held)
            self.buf.i32_const(1 << (vocab.WIDTHS[prim] - 1))
            self.buf.op(OP_I32_EQ)
            self.buf.trap_if()
            self.buf.local_get(held)

    def _emit_convert(
        self,
        src: vocab.PrimitiveType,
        s: mir.ValType,
        dst: vocab.PrimitiveType,
        v: mir.ValType,
        op_loc: int,
    ) -> None:
        self.buf.local_get(op_loc)
        if src == dst:
            return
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
# Liveness-colored shadow stack slot allocator
#


def assign_frame_slots(
    fn: mir.Function, param_set: set[int]
) -> tuple[dict[int, int], int]:
    """Pack non-overlapping `"slot"` locals into a minimal aligned shadow frame."""
    frame_slots = {
        d.id for d in fn.locals if d.storage == "slot" and d.id not in param_set
    }
    if not frame_slots:
        return {}, 0

    first: dict[int, int] = {}
    last: dict[int, int] = {}
    alias: dict[int, int] = {}
    pos = 0

    def touch(lid: int | None, at: int) -> None:
        if lid is None:
            return
        root = alias.get(lid, lid)
        if root in frame_slots:
            if root not in first:
                first[root] = at
            last[root] = max(last.get(root, at), at)

    def walk(stmts: tuple[mir.Stmt, ...]) -> None:
        nonlocal pos
        for stmt in stmts:
            at = pos
            pos += 1
            match stmt:
                case mir.OffsetAddr(dst=dst, base=base):
                    touch(base, at)
                    root = alias.get(base, base)
                    if root in frame_slots:
                        alias[dst] = root
                case mir.IndexAddr(dst=dst, base=base, index=idx):
                    touch(base, at)
                    touch(idx, at)
                    root = alias.get(base, base)
                    if root in frame_slots:
                        alias[dst] = root
                case mir.If(cond=cond, then=then, otherwise=otherwise):
                    touch(cond, at)
                    walk(then)
                    walk(otherwise)
                case mir.Loop(body=body):
                    loop_start = at
                    walk(body)
                    loop_end = pos
                    for sid in first:
                        if first[sid] < loop_start and last[sid] >= loop_start:
                            last[sid] = max(last[sid], loop_end)
                case _:
                    for lid in stmt_locals(stmt):
                        touch(lid, at)

    walk(fn.body)

    used = sorted(first, key=lambda sid: (first[sid], -fn.locals[sid].layout.size))
    active: list[tuple[int, int, int]] = []
    offsets: dict[int, int] = {}
    frame_size = 0
    for sid in used:
        start, end = first[sid], last[sid]
        active = [a for a in active if a[0] >= start]
        lay = fn.locals[sid].layout
        off = 0
        for _, a_start, a_end in sorted(active, key=lambda a: a[1]):
            if off + lay.size <= a_start:
                break
            if off < a_end:
                off = mir.align_up(a_end, lay.align)
        offsets[sid] = off
        active.append((end, off, off + lay.size))
        frame_size = max(frame_size, off + lay.size)
    return offsets, frame_size


def stmt_locals(stmt: mir.Stmt) -> tuple[int, ...]:
    """Return every local ID directly referenced by a non-control `mir.Stmt`."""
    match stmt:
        case mir.ConstScalar(dst=d) | mir.ConstAddr(dst=d) | mir.InitBytes(dst=d):
            return (d,)
        case (
            mir.CopyScalar(dst=a, src=b)
            | mir.Unary(dst=a, operand=b)
            | mir.Convert(dst=a, operand=b)
            | mir.LoadScalar(dst=a, addr=b)
            | mir.StoreScalar(addr=a, src=b)
            | mir.CloneMem(dst=a, src=b)
            | mir.OverwriteMem(dst_addr=a, src=b)
            | mir.RetainCtrl(dst_ctrl=a, src_ctrl=b)
        ):
            return (a, b)
        case mir.Binary(dst=a, left=b, right=c):
            return (a, b, c)
        case mir.BoundsCheck(index=idx, limit=limit, const_limit=const_limit):
            return (idx,) if const_limit else (idx, limit)
        case mir.BoxArc(dst_ctrl=dst, src=src):
            return (dst,) if src is None else (dst, src)
        case mir.ExtractCtrl(dst_ctrl=dst, src=src, dst_data=data):
            return (dst, src) if data is None else (dst, src, data)
        case mir.MakeFatPtr(dst=dst, data=data, ctrl=ctrl, length=length):
            return tuple(x for x in (dst, data, ctrl, length) if x is not None)
        case mir.Assemble(dst=dst, fields=fields):
            return (dst, *(v for _, v in fields))
        case mir.Drop(local=loc):
            return (loc,)
        case mir.Call(dst=dst, args=args):
            return args if dst is None else (dst, *args)
        case mir.Return(value=val):
            return () if val is None else (val,)
        case _:
            return ()


#
# ARC retain / drop glue helpers (driven purely by `mir.ArcPlan`)
#


def emit_arc_op(
    emitter: Emitter,
    buf: CodeBuf,
    plan: mir.ArcPlan,
    addr_loc: int,
    offset: int = 0,
    *,
    retain: bool,
) -> None:
    if isinstance(plan, mir.ArcWord):
        buf.load_ptr_at(addr_loc, offset + plan.offset)
        buf.call(arc_fn_name(weak=plan.weak, retain=retain))
        return
    buf.push_ptr_offset(addr_loc, offset)
    buf.call(emitter.arc_helper(plan, retain=retain))


def emit_arc_loop(
    emitter: Emitter,
    buf: CodeBuf,
    alloc: Callable[[mir.ValType], int],
    *,
    base: int,
    start_offset: int,
    push_count: Callable[[], None],
    stride: int,
    element: mir.ArcPlan,
    retain: bool,
) -> None:
    idx_loc = alloc(emitter.arch.ptr)
    cur_loc = alloc(emitter.arch.ptr)
    buf.ptr_const(0)
    buf.local_set(idx_loc)
    buf.add_ptr_const(cur_loc, base, start_offset)
    buf.block()
    buf.loop()
    buf.local_get(idx_loc)
    push_count()
    buf.op(emitter.arch.ptr_ge_u)
    buf.br_if(1)
    emit_arc_op(emitter, buf, element, cur_loc, 0, retain=retain)
    buf.add_ptr_const(cur_loc, cur_loc, stride)
    buf.add_ptr_const(idx_loc, idx_loc, 1)
    buf.br(0)
    buf.end()
    buf.end()


def emit_arc_body(
    emitter: Emitter,
    buf: CodeBuf,
    extra: list[mir.ValType],
    param_count: int,
    plan: mir.ArcPlan,
    addr_loc: int,
    *,
    retain: bool,
) -> None:
    def alloc(vt: mir.ValType) -> int:
        idx = param_count + len(extra)
        extra.append(vt)
        return idx

    match plan:
        case mir.ArcWord():
            emit_arc_op(emitter, buf, plan, addr_loc, 0, retain=retain)
        case mir.ArcFields(fields=fields):
            for off, sub in fields:
                emit_arc_op(emitter, buf, sub, addr_loc, off, retain=retain)
        case mir.ArcArray(length=length, stride=stride, element=element):
            emit_arc_loop(
                emitter,
                buf,
                alloc,
                base=addr_loc,
                start_offset=0,
                push_count=lambda: buf.ptr_const(length),
                stride=stride,
                element=element,
                retain=retain,
            )
        case mir.ArcCases(cases=cases):
            tag_loc = alloc("i32")
            buf.load_i32_into(tag_loc, addr_loc, 0)
            for tag, sub in cases:
                buf.local_get(tag_loc)
                buf.i32_const(tag)
                buf.op(OP_I32_EQ)
                buf.if_()
                emit_arc_op(emitter, buf, sub, addr_loc, 0, retain=retain)
                buf.end()


def arc_fn_name(*, weak: bool, retain: bool) -> str:
    if weak:
        return FN_ARC_RETAIN_WEAK if retain else FN_ARC_RELEASE_WEAK
    return FN_ARC_RETAIN_STRONG if retain else FN_ARC_RELEASE_STRONG


#
# Binary encoding tables and constants
#


DATA_START = 16
STACK_SIZE = 65536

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

OP_UNREACHABLE = 0x00
OP_RETURN = 0x0F
OP_DROP = 0x1A
OP_I32_EQZ = 0x45
OP_I32_EQ = 0x46
OP_I32_LT_U = 0x49
OP_I32_GT_U = 0x4B
OP_I32_GE_U = 0x4F
OP_I32_ADD = 0x6A
OP_I32_SUB = 0x6B
OP_I32_MUL = 0x6C

ARCHS: Mapping[vocab.Arch, ArchSpec] = {
    "wasm32": ArchSpec(
        ptr="i32",
        ptr_size=4,
        ptr_align_log2=2,
        ptr_const_op=0x41,
        ptr_load_op=0x28,
        ptr_store_op=0x36,
        ptr_add=OP_I32_ADD,
        ptr_sub=OP_I32_SUB,
        ptr_mul=OP_I32_MUL,
        ptr_lt_u=OP_I32_LT_U,
        ptr_ge_u=OP_I32_GE_U,
        mem_flags=0x00,
    ),
    "wasm64": ArchSpec(
        ptr="i64",
        ptr_size=8,
        ptr_align_log2=3,
        ptr_const_op=0x42,
        ptr_load_op=0x29,
        ptr_store_op=0x37,
        ptr_add=0x7C,
        ptr_sub=0x7D,
        ptr_mul=0x7E,
        ptr_lt_u=0x54,
        ptr_ge_u=0x5A,
        mem_flags=0x04,
    ),
}

# (load_op, store_op, align_log2)
PRIM_MEM: Mapping[vocab.PrimitiveType, tuple[int, int, int]] = {
    "Bool": (0x2D, 0x3A, 0),
    "UInt8": (0x2D, 0x3A, 0),
    "Int8": (0x2C, 0x3A, 0),
    "UInt16": (0x2F, 0x3B, 1),
    "Int16": (0x2E, 0x3B, 1),
    "Int32": (0x28, 0x36, 2),
    "UInt32": (0x28, 0x36, 2),
    "Float32": (0x2A, 0x38, 2),
    "Int64": (0x29, 0x37, 3),
    "UInt64": (0x29, 0x37, 3),
    "Float64": (0x2B, 0x39, 3),
}

INTRINSICS: Mapping[str, bytes] = {
    "heap_base": b"\x23" + bytes((GLOBAL_HEAP_BASE,)) + b"\x0b",
    "heap_end": b"\x23" + bytes((GLOBAL_HEAP_END,)) + b"\x0b",
    "set_heap_end": b"\x20\x00\x24" + bytes((GLOBAL_HEAP_END,)) + b"\x0b",
    "free_head": b"\x23" + bytes((GLOBAL_FREE_HEAD,)) + b"\x0b",
    "set_free_head": b"\x20\x00\x24" + bytes((GLOBAL_FREE_HEAD,)) + b"\x0b",
    "memory_size": b"\x3f\x00\x0b",
    "memory_grow": b"\x20\x00\x40\x00\x0b",
    "mem_copy": b"\x20\x00\x20\x01\x20\x02\xfc\x0a\x00\x00\x0b",
    "mem_fill": b"\x20\x00\x20\x01\x20\x02\xfc\x0b\x00\x0b",
    "call_drop": b"\x20\x00\x20\x01\x11" + bytes((DROP_SIG_INDEX,)) + b"\x00\x0b",
    "f32_bits": b"\x20\x00\xbc\x0b",
    "f64_bits": b"\x20\x00\xbd\x0b",
}

SCALAR_BYTES: Mapping[mir.ValType, bytes] = {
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

INT_TO_FLOAT: Mapping[tuple[mir.ValType, mir.ValType, bool], int] = {
    ("i32", "f32", False): 0xB2,
    ("i32", "f32", True): 0xB3,
    ("i64", "f32", False): 0xB4,
    ("i64", "f32", True): 0xB5,
    ("i32", "f64", False): 0xB7,
    ("i32", "f64", True): 0xB8,
    ("i64", "f64", False): 0xB9,
    ("i64", "f64", True): 0xBA,
}

FLOAT_TO_INT: Mapping[tuple[mir.ValType, mir.ValType, bool], int] = {
    ("f32", "i32", False): 0x00,
    ("f32", "i32", True): 0x01,
    ("f64", "i32", False): 0x02,
    ("f64", "i32", True): 0x03,
    ("f32", "i64", False): 0x04,
    ("f32", "i64", True): 0x05,
    ("f64", "i64", False): 0x06,
    ("f64", "i64", True): 0x07,
}


def binary_opcode(op: vocab.BinaryOperator, v: mir.ValType, signed: bool) -> int:
    if v in ("i32", "i64"):
        entry = INT_OPS[v][op]
        return entry if isinstance(entry, int) else entry[0 if signed else 1]
    assert v in ("f32", "f64")
    return FLOAT_OPS[v][op]


def encode_func_type(
    params: tuple[mir.ValType, ...], result: mir.ValType | None
) -> bytes:
    p = vec([SCALAR_BYTES[t] for t in params])
    r = vec([] if result is None else [SCALAR_BYTES[result]])
    return b"\x60" + p + r


def encode_blocktype(type_: mir.ValType | None) -> bytes:
    return b"\x40" if type_ is None else SCALAR_BYTES[type_]


def encode_locals(types: tuple[mir.ValType, ...]) -> bytes:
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
