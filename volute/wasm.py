"""Encode a verified `mir.Program` directly into a Wasm32 or Wasm64 linear-memory `.wasm` binary.

All monomorphization, layout calculation, zero-size erasure, place addressing,
and ARC lifetime placement are already settled and statically verified in
`mir.py`. This module only emits Wasm bytecode, drop/retain glue, externref
thunks, and binary module sections.
"""

import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import mir, tir, vocab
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

    def store_ptr_const_words(self, base: int, *vals: int) -> None:
        for i, val in enumerate(vals):
            self.store_ptr_const(base, val, i * self.arch.ptr_size)

    def load_i32_at(self, base: int, offset: int = 0) -> None:
        self.local_get(base)
        self.load_i32(offset)

    def load_i32_into(self, dst: int, base: int, offset: int = 0) -> None:
        self.load_i32_at(base, offset)
        self.local_set(dst)

    def store_i32_const(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.i32_const(val)
        self.store_i32(offset)

    def add_ptr_const(self, dst: int, base: int, delta: int) -> None:
        self.local_get(base)
        self.ptr_const(delta)
        self.op(self.arch.ptr_add)
        self.local_set(dst)

    def add_i32_const(self, dst: int, base: int, delta: int) -> None:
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
        self.ptr_const(size)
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
# Program encoder (`mir.Program -> bytes`)
#


@dataclass
class Emitter:
    program: mir.Program
    data_buf: bytearray = field(default_factory=bytearray)
    data_index: dict[tuple[int, bytes], int] = field(default_factory=dict)
    type_ids: dict[str, int] = field(default_factory=dict)
    type_names: list[str] = field(default_factory=list)
    arc_helpers: dict[tuple[tir.Type, bool], str] = field(default_factory=dict)
    drop_fns: dict[tir.Type, int] = field(default_factory=dict)
    span_drop_fns: dict[tir.Type, int] = field(default_factory=dict)
    drop_table: list[str] = field(default_factory=list)
    extern_drop_idx: int | None = None
    has_extern_box: bool = False
    imports: list[CompiledFunc] = field(default_factory=list)
    defined: list[CompiledFunc] = field(default_factory=list)

    @property
    def arch(self) -> ArchSpec:
        return ARCHS[self.program.arch]

    def layout_of(self, type_: tir.Type) -> mir.Layout:
        return self.program.layouts[type_]

    def encode(self) -> bytes:
        for intr in self.program.intrinsics:
            self._emit_intrinsic(intr)
        for ext in self.program.externs:
            self._emit_extern(ext)
        for fn in self.program.functions:
            self._emit_function(fn)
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

    def type_id(self, name: str) -> int:
        if name not in self.type_ids:
            self.type_ids[name] = len(self.type_names)
            self.type_names.append(name)
        return self.type_ids[name]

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

    def _wasm_signature(
        self, param_types: tuple[tir.Type, ...], res_ty: tir.Type
    ) -> tuple[tuple[mir.ValType, ...], mir.ValType | None]:
        res_lay = self.layout_of(res_ty)
        params: list[mir.ValType] = [self.arch.ptr] if res_lay.is_aggregate else []
        for p_ty in param_types:
            p_lay = self.layout_of(p_ty)
            if not p_lay.zero_size:
                params.append(p_lay.scalar or self.arch.ptr)
        return tuple(params), res_lay.scalar

    def _emit_intrinsic(self, intr: mir.IntrinsicFunc) -> None:
        params, res = self._wasm_signature(intr.param_types, intr.result_type)
        match intr.link_name:
            case "bytes_type_id":
                body = b"\x41" + sleb(self.type_id("[]UInt8")) + b"\x0b"
            case "size_of":
                body = (
                    bytes((self.arch.ptr_const_op,))
                    + sleb(self.layout_of(intr.type_args[0]).size)
                    + b"\x0b"
                )
            case "align_of":
                body = (
                    bytes((self.arch.ptr_const_op,))
                    + sleb(self.layout_of(intr.type_args[0]).align)
                    + b"\x0b"
                )
            case "span_drop_fn":
                idx = self.span_drop_fn_index(intr.type_args[0])
                body = b"\x41" + sleb(idx) + b"\x0b"
            case "span_type_id":
                name = tir.describe(tir.SpanType(intr.type_args[0]), qualified=True)
                body = b"\x41" + sleb(self.type_id(name)) + b"\x0b"
            case "word0" | "word1" | "word2":
                b = CodeBuf(self.arch)
                b.local_get(0)
                b.load_ptr(int(intr.link_name[-1]) * self.arch.ptr_size)
                b.end()
                body = b"".join(p for p in b.finish() if isinstance(p, bytes))
            case "store2":
                b = CodeBuf(self.arch)
                b.store_ptr_words(0, 1, 2)
                b.end()
                body = b"".join(p for p in b.finish() if isinstance(p, bytes))
            case "store3":
                b = CodeBuf(self.arch)
                b.store_ptr_words(0, 1, 2, 3)
                b.end()
                body = b"".join(p for p in b.finish() if isinstance(p, bytes))
            case _:
                body = INTRINSICS[intr.link_name]
        self.defined.append(CompiledFunc(intr.name, params, res, (), (body,)))

    def _emit_extern(self, ext: mir.ExternFunc) -> None:
        params, res = self._wasm_signature(ext.param_types, ext.result_type)
        if (
            any(tir.is_extern_struct(p) for p in ext.param_types)
            or tir.is_extern_struct(ext.result_type)
            or tir.extern_option_inner(ext.result_type) is not None
        ):
            self._emit_extern_thunk(ext, params, res)
        else:
            self.imports.append(
                CompiledFunc(ext.name, params, res, link_name=ext.link_name)
            )

    def _emit_function(self, fn: mir.Function) -> None:
        enc = FnEncoder(emitter=self, fn=fn)
        compiled = enc.encode()
        self.defined.append(compiled)

    def arc_helper(self, type_: tir.Type, *, retain: bool) -> str:
        """Emit and cache `__retain.<T>(ptr)` or `__drop.<T>(ptr)`."""
        key = (type_, retain)
        if key in self.arc_helpers:
            return self.arc_helpers[key]
        prefix = "__retain" if retain else "__drop"
        fn_name = f"{prefix}.{tir.describe(type_, qualified=True)}"
        self.arc_helpers[key] = fn_name
        buf = CodeBuf(self.arch)
        extra: list[mir.ValType] = []
        emit_arc_body(self, buf, extra, 1, type_, 0, retain=retain)
        buf.end()
        self.defined.append(
            CompiledFunc(fn_name, (self.arch.ptr,), None, tuple(extra), buf.finish())
        )
        return fn_name

    def drop_fn_index(self, type_: tir.Type) -> int:
        """Return table index of `drop(ptr)` for `type_`, or 0 if no inner ARC."""
        if not self.layout_of(type_).has_arc:
            return 0
        if type_ in self.drop_fns:
            return self.drop_fns[type_]
        idx = len(self.drop_table) + 1
        self.drop_fns[type_] = idx
        self.drop_table.append(self.arc_helper(type_, retain=False))
        return idx

    def span_drop_fn_index(self, elem_ty: tir.Type) -> int:
        """Return table index of `__drop_span.<T>(base)`, or 0 if `T` has no ARC."""
        elem_lay = self.layout_of(elem_ty)
        if not elem_lay.has_arc:
            return 0
        if elem_ty in self.span_drop_fns:
            return self.span_drop_fns[elem_ty]
        fn_name = f"__drop_span.{tir.describe(elem_ty, qualified=True)}"
        idx = len(self.drop_table) + 1
        self.span_drop_fns[elem_ty] = idx
        self.drop_table.append(fn_name)
        buf = CodeBuf(self.arch)
        extra: list[mir.ValType] = [self.arch.ptr, self.arch.ptr, self.arch.ptr]
        # param 0 = base; local 1 = count, local 2 = idx, local 3 = cur
        prefix = max(self.arch.ptr_size, elem_lay.align)
        buf.load_ptr_into(1, 0, 0)
        buf.ptr_const(0)
        buf.local_set(2)
        buf.add_ptr_const(3, 0, prefix)
        buf.block()
        buf.loop()
        buf.local_get(2)
        buf.local_get(1)
        buf.op(self.arch.ptr_ge_u)
        buf.br_if(1)
        emit_arc_op(self, buf, elem_ty, 3, retain=False)
        buf.add_ptr_const(3, 3, elem_lay.stride)
        buf.add_ptr_const(2, 2, 1)
        buf.br(0)
        buf.end()
        buf.end()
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
        self.extern_drop_idx = drop_idx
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

    def _emit_extern_thunk(
        self,
        ext: mir.ExternFunc,
        params: tuple[mir.ValType, ...],
        res: mir.ValType | None,
    ) -> None:
        res_ty = ext.result_type
        res_lay = self.layout_of(res_ty)
        opt_inner = tir.extern_option_inner(res_ty)
        returns_ref = tir.is_extern_struct(res_ty) or opt_inner is not None
        pass_ret_ptr = res_lay.is_aggregate and not returns_ref
        param_entries: list[tuple[tir.Type, int]] = []
        idx = 1 if res_lay.is_aggregate else 0
        for p_ty in ext.param_types:
            if not self.layout_of(p_ty).zero_size:
                param_entries.append((p_ty, idx))
                idx += 1

        raw_params: list[mir.ValType] = [self.arch.ptr] if pass_ret_ptr else []
        for p_ty, _ in param_entries:
            raw_params.append(
                "externref"
                if tir.is_extern_struct(p_ty)
                else (self.layout_of(p_ty).scalar or self.arch.ptr)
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
        for p_ty, p_idx in param_entries:
            if tir.is_extern_struct(p_ty):
                b.local_get(p_idx)
                b.load_ptr(0)
                b.load_i32(mir.ARC_HEADER_SIZE)
                b.table_get(TABLE_EXTERN)
            else:
                b.local_get(p_idx)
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
                b.store_i32_const(0, 0, 0)
                b.else_()
                b.store_i32_const(0, 1, 0)
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(self.type_id(tir.describe(opt_inner, qualified=True)))
                b.call(box_fn)
                b.store_ptr(val_off)
                b.end()
            else:
                b.trap_if()
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(self.type_id(tir.describe(res_ty, qualified=True)))
                b.call(box_fn)
                b.store_ptr(0)
        b.end()
        self.defined.append(
            CompiledFunc(ext.name, params, res, tuple(extra_locals), b.finish())
        )

    def _encode_module(self) -> bytes:
        name_ptrs = [
            (self.constant(raw), len(raw))
            for n in self.type_names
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

        # Signature 0 is always `(ptr) -> ()` for drop_fn `call_indirect`.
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
# Straight-line MIR function encoder (`mir.Function -> CompiledFunc`)
#


@dataclass
class FnEncoder:
    emitter: Emitter
    fn: mir.Function
    wasm_locals: dict[int, int] = field(default_factory=dict)
    param_types: list[mir.ValType] = field(default_factory=list)
    extra_locals: list[mir.ValType] = field(default_factory=list)
    slot_offsets: list[tuple[int, int]] = field(default_factory=list)
    frame_size: int = 0
    fp_local: int | None = None
    buf: CodeBuf = field(init=False)
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.buf = CodeBuf(self.emitter.arch)

    @property
    def arch(self) -> ArchSpec:
        return self.emitter.arch

    def layout_of(self, ty: tir.Type) -> mir.Layout:
        return self.emitter.layout_of(ty)

    def alloc_extra(self, vt: mir.ValType) -> int:
        idx = len(self.param_types) + len(self.extra_locals)
        self.extra_locals.append(vt)
        return idx

    def encode(self) -> CompiledFunc:
        param_set = set(self.fn.param_locals)
        if self.fn.ret_slot is not None:
            self.wasm_locals[self.fn.ret_slot] = 0
            self.param_types.append(self.arch.ptr)
        for pid in self.fn.param_locals:
            decl = self.fn.locals[pid]
            lay = self.layout_of(decl.type)
            self.wasm_locals[pid] = len(self.param_types)
            self.param_types.append(lay.scalar or self.arch.ptr)

        for decl in self.fn.locals:
            if decl.id in param_set or decl.id == self.fn.ret_slot:
                continue
            match decl.storage:
                case "zero":
                    pass
                case "scalar":
                    vt = self.layout_of(decl.type).scalar
                    assert vt is not None
                    self.wasm_locals[decl.id] = self.alloc_extra(vt)
                case "addr" | "arc":
                    self.wasm_locals[decl.id] = self.alloc_extra(self.arch.ptr)
                case "slot":
                    lay = self.layout_of(decl.type)
                    if self.fp_local is None:
                        self.fp_local = self.alloc_extra(self.arch.ptr)
                    offset = mir.align_up(self.frame_size, lay.align)
                    self.frame_size = offset + lay.size
                    wloc = self.alloc_extra(self.arch.ptr)
                    self.wasm_locals[decl.id] = wloc
                    self.slot_offsets.append((wloc, offset))

        self._emit_stmts(self.fn.body)
        res_lay = self.layout_of(self.fn.result_type)
        parts = self._finalize_frame(res_lay.scalar)
        return CompiledFunc(
            name=self.fn.name,
            params=tuple(self.param_types),
            result=res_lay.scalar,
            extra_locals=tuple(self.extra_locals),
            parts=parts,
            export=self.fn.export,
        )

    def _finalize_frame(
        self, wasm_result: mir.ValType | None
    ) -> tuple[bytes | str, ...]:
        if self.frame_size == 0 or self.fp_local is None:
            self.buf.end()
            return self.buf.finish()
        aligned = mir.align_up(self.frame_size, 16)
        self.buf.end()
        body = self.buf.finish()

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
        for wloc, offset in self.slot_offsets:
            if offset == 0:
                pro.local_get(self.fp_local)
                pro.local_set(wloc)
            else:
                pro.add_ptr_const(wloc, self.fp_local, offset)
        return (*pro.finish(), *body)

    def _emit_restore_sp(self) -> None:
        if self.frame_size == 0 or self.fp_local is None:
            return
        aligned = mir.align_up(self.frame_size, 16)
        self.buf.local_get(self.fp_local)
        self.buf.ptr_const(aligned)
        self.buf.op(self.arch.ptr_add)
        self.buf.global_set(GLOBAL_SP)

    def _emit_stmts(self, stmts: tuple[mir.Stmt, ...]) -> None:
        for stmt in stmts:
            self._emit_stmt(stmt)

    def _emit_stmt(self, stmt: mir.Stmt) -> None:
        w = self.wasm_locals
        match stmt:
            case mir.ConstScalar(dst=dst, value=value, type=ty):
                self.buf.const(
                    mir.prim_spec(ty.name, self.emitter.program.arch)[0],
                    int(value) if isinstance(value, bool) else value,
                )
                self.buf.local_set(w[dst])
            case mir.ConstBytes(dst=dst, content=content):
                addr = self.emitter.constant(content) if content else 0
                self.buf.store_ptr_const_words(w[dst], addr, len(content), 0)
            case mir.ConstAddr(dst=dst, content=content, align=align):
                addr = self.emitter.constant(content, align=align)
                self.buf.ptr_const(addr)
                self.buf.local_set(w[dst])
            case mir.InitBytes(dst=dst, content=content, align=align):
                self.buf.local_get(w[dst])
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
            case mir.Unary(dst=dst, op=op, prim=prim, operand=op_id):
                self._emit_unary(op, prim, w[op_id])
                self.buf.local_set(w[dst])
            case mir.Binary(dst=dst, op=op, prim=prim, left=left, right=right):
                self._emit_binary(op, prim, w[left], w[right])
                self.buf.local_set(w[dst])
            case mir.Convert(dst=dst, src_prim=src_p, dst_prim=dst_p, operand=op_id):
                self._emit_convert(src_p, dst_p, w[op_id])
                self.buf.local_set(w[dst])
            case mir.SlotAddr(dst=dst, slot=slot):
                self.buf.local_get(w[slot])
                self.buf.local_set(w[dst])
            case mir.ArcPayloadAddr(dst=dst, ctrl=ctrl):
                lay = self.layout_of(self.fn.locals[ctrl].type)
                header = max(mir.ARC_HEADER_SIZE, lay.align)
                self.buf.add_ptr_const(w[dst], w[ctrl], header)
            case mir.OffsetAddr(dst=dst, base=base, offset=offset):
                self.buf.add_ptr_const(w[dst], w[base], offset)
            case mir.IndexAddr(dst=dst, base=base, index=idx, stride=stride):
                self.buf.local_get(w[base])
                self.buf.local_get(w[idx])
                if stride != 1:
                    self.buf.ptr_const(stride)
                    self.buf.op(self.arch.ptr_mul)
                self.buf.op(self.arch.ptr_add)
                self.buf.local_set(w[dst])
            case mir.BoundsCheck(index=idx, length=length):
                self.buf.local_get(w[idx])
                self.buf.ptr_const(length)
                self.buf.op(self.arch.ptr_ge_u)
                self.buf.trap_if()
            case mir.BoundsCheckDynamic(index=idx, span_slot=span):
                self.buf.local_get(w[idx])
                self.buf.load_ptr_at(w[span], self.arch.ptr_size)
                self.buf.op(self.arch.ptr_ge_u)
                self.buf.trap_if()
            case mir.LoadWord(dst=dst, base=base, offset=offset):
                self.buf.load_ptr_into(w[dst], w[base], offset)
            case mir.LoadScalar(dst=dst, addr=addr, type=ty):
                self.buf.local_get(w[addr])
                self._load_scalar(ty)
                self.buf.local_set(w[dst])
            case mir.StoreScalar(addr=addr, src=src, type=ty):
                self.buf.local_get(w[addr])
                self.buf.local_get(w[src])
                self._store_scalar(ty)
            case mir.ReadTag(dst=dst, addr=addr):
                self.buf.load_i32_into(w[dst], w[addr], 0)
            case mir.CloneMem(dst=dst, src=src, type=ty):
                lay = self.layout_of(ty)
                self.buf.copy_mem(w[dst], w[src], lay.size)
                emit_arc_op(self.emitter, self.buf, ty, w[dst], retain=True)
            case mir.MoveToRet(src=src, type=ty):
                assert self.fn.ret_slot is not None
                self.buf.copy_mem(w[self.fn.ret_slot], w[src], self.layout_of(ty).size)
            case mir.OverwriteMem(dst_addr=dst_addr, src=src, type=ty):
                emit_arc_op(self.emitter, self.buf, ty, w[dst_addr], retain=False)
                self.buf.copy_mem(w[dst_addr], w[src], self.layout_of(ty).size)
            case mir.BoxArc(dst_ctrl=dst_ctrl, src=src, type=ty):
                lay = self.layout_of(ty)
                self.buf.ptr_const(lay.size)
                self.buf.ptr_const(lay.align)
                self.buf.i32_const(self.emitter.drop_fn_index(ty))
                self.buf.i32_const(
                    self.emitter.type_id(tir.describe(ty, qualified=True))
                )
                self.buf.call(FN_ARC_ALLOC)
                self.buf.local_set(w[dst_ctrl])
                if src is not None:
                    header = max(mir.ARC_HEADER_SIZE, lay.align)
                    payload = self.alloc_extra(self.arch.ptr)
                    self.buf.add_ptr_const(payload, w[dst_ctrl], header)
                    if lay.scalar is not None:
                        self.buf.local_get(payload)
                        self.buf.local_get(w[src])
                        self._store_scalar(ty)
                    else:
                        self.buf.copy_mem(payload, w[src], lay.size)
            case mir.RetainCtrl(dst_ctrl=dst_ctrl, src_ctrl=src_ctrl):
                self.buf.local_get(w[src_ctrl])
                self.buf.local_tee(w[dst_ctrl])
                self.buf.call(FN_ARC_RETAIN_STRONG)
            case mir.ExtractPtr(dst_data=dst_data, dst_ctrl=dst_ctrl, src_ptr=src_ptr):
                self.buf.load_ptr_into(w[dst_data], w[src_ptr], 0)
                self.buf.load_ptr_into(w[dst_ctrl], w[src_ptr], self.arch.ptr_size)
            case mir.ExtractSpanCtrl(dst_ctrl=dst_ctrl, src_span=src_span):
                self.buf.load_ptr_into(w[dst_ctrl], w[src_span], self.arch.ptr_size * 2)
            case mir.MakePtr(dst=dst, data=data, ctrl=ctrl):
                self.buf.store_ptr_words(w[dst], w[data], w[ctrl])
            case mir.MakeSpan(dst=dst, data=data, length=length, ctrl=ctrl):
                self.buf.store_ptr_words(w[dst], w[data], w[length], w[ctrl])
            case mir.MakeZeroSpan(dst=dst, length=length):
                self.buf.store_ptr_const_words(w[dst], 0, length, 0)
            case mir.Assemble(dst=dst, tag=tag, fields=fields):
                if tag is not None:
                    self.buf.store_i32_const(w[dst], tag, 0)
                tmp_addr: int | None = None
                for offset, val, fty in fields:
                    flay = self.layout_of(fty)
                    if offset == 0:
                        target = w[dst]
                    else:
                        if tmp_addr is None:
                            tmp_addr = self.alloc_extra(self.arch.ptr)
                        self.buf.add_ptr_const(tmp_addr, w[dst], offset)
                        target = tmp_addr
                    if flay.scalar is not None:
                        self.buf.local_get(target)
                        self.buf.local_get(w[val])
                        self._store_scalar(fty)
                    else:
                        self.buf.copy_mem(target, w[val], flay.size)
            case mir.DropVal(slot=slot, type=ty):
                emit_arc_op(self.emitter, self.buf, ty, w[slot], retain=False)
            case mir.DropCtrl(ctrl=ctrl):
                self.buf.call_local(FN_ARC_RELEASE_STRONG, w[ctrl])
            case mir.Call(dst=dst, callee=callee, args=args, result_type=res_ty):
                res_lay = self.layout_of(res_ty)
                if res_lay.is_aggregate:
                    assert dst is not None
                    self.buf.local_get(w[dst])
                for a in args:
                    self.buf.local_get(w[a])
                self.buf.call(callee)
                if res_lay.scalar is not None:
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

    def _load_scalar(self, type_: tir.Type) -> None:
        if isinstance(type_, tir.PtrType):
            self.buf.load_ptr(0)
            return
        assert isinstance(type_, tir.PrimitiveType)
        self.buf.raw(mir.prim_spec(type_.name, self.emitter.program.arch)[2])

    def _store_scalar(self, type_: tir.Type) -> None:
        if isinstance(type_, tir.PtrType):
            self.buf.store_ptr(0)
            return
        assert isinstance(type_, tir.PrimitiveType)
        self.buf.raw(mir.prim_spec(type_.name, self.emitter.program.arch)[3])

    def _emit_unary(
        self, op: vocab.UnaryOperator, prim: vocab.PrimitiveType, op_loc: int
    ) -> None:
        v = mir.prim_spec(prim, self.emitter.program.arch)[0]
        match op:
            case "+":
                self.buf.local_get(op_loc)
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
            case _:
                raise InternalError(f"unexpected unary op {op}")

    def _emit_binary(
        self,
        op: vocab.BinaryOperator,
        prim: vocab.PrimitiveType,
        left_loc: int,
        right_loc: int,
    ) -> None:
        v = mir.prim_spec(prim, self.emitter.program.arch)[0]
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
        self, src: vocab.PrimitiveType, dst: vocab.PrimitiveType, op_loc: int
    ) -> None:
        self.buf.local_get(op_loc)
        if src == dst:
            return
        arch = self.emitter.program.arch
        s, v = mir.prim_spec(src, arch)[0], mir.prim_spec(dst, arch)[0]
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
# ARC retain / drop glue helpers
#


def emit_arc_op(
    emitter: Emitter,
    buf: CodeBuf,
    concrete: tir.Type,
    addr_loc: int,
    *,
    retain: bool,
) -> None:
    if not emitter.layout_of(concrete).has_arc:
        return
    ptr_size = emitter.arch.ptr_size
    strong_fn = FN_ARC_RETAIN_STRONG if retain else FN_ARC_RELEASE_STRONG
    weak_fn = FN_ARC_RETAIN_WEAK if retain else FN_ARC_RELEASE_WEAK
    match concrete:
        case tir.PtrType(kind="strong"):
            buf.load_ptr_at(addr_loc, ptr_size)
            buf.call(strong_fn)
        case tir.PtrType(kind="weak"):
            buf.load_ptr_at(addr_loc, ptr_size)
            buf.call(weak_fn)
        case tir.SpanType():
            buf.load_ptr_at(addr_loc, ptr_size * 2)
            buf.call(strong_fn)
        case tir.StructType(decl=decl) if decl.is_extern:
            buf.load_ptr_at(addr_loc, 0)
            buf.call(strong_fn)
        case _:
            buf.call_local(emitter.arc_helper(concrete, retain=retain), addr_loc)


def emit_arc_body(
    emitter: Emitter,
    buf: CodeBuf,
    extra: list[mir.ValType],
    param_count: int,
    concrete: tir.Type,
    addr_loc: int,
    *,
    retain: bool,
) -> None:
    def alloc_local(vt: mir.ValType) -> int:
        idx = param_count + len(extra)
        extra.append(vt)
        return idx

    def walk_fields(
        field_types: tuple[tir.Type, ...], offsets: tuple[int, ...]
    ) -> None:
        sub_loc: int | None = None
        for ty, off in zip(field_types, offsets, strict=True):
            if not emitter.layout_of(ty).has_arc:
                continue
            if off == 0:
                target = addr_loc
            else:
                if sub_loc is None:
                    sub_loc = alloc_local(emitter.arch.ptr)
                buf.add_ptr_const(sub_loc, addr_loc, off)
                target = sub_loc
            emit_arc_op(emitter, buf, ty, target, retain=retain)

    lay = emitter.layout_of(concrete)
    match concrete:
        case tir.PtrType() | tir.SpanType():
            emit_arc_op(emitter, buf, concrete, addr_loc, retain=retain)
        case tir.StructType(decl=decl) if decl.is_extern:
            emit_arc_op(emitter, buf, concrete, addr_loc, retain=retain)
        case tir.StructType() | tir.RecordType():
            walk_fields(
                tuple(f.type for f in tir.fields_of(concrete)), lay.field_offsets
            )
        case tir.ArrayType(element=element, length=length):
            elem_lay = emitter.layout_of(element)
            if length == 0 or not elem_lay.has_arc:
                return
            idx_loc = alloc_local(emitter.arch.ptr)
            cur_loc = alloc_local(emitter.arch.ptr)
            buf.ptr_const(0)
            buf.local_set(idx_loc)
            buf.local_get(addr_loc)
            buf.local_set(cur_loc)
            buf.block()
            buf.loop()
            buf.local_get(idx_loc)
            buf.ptr_const(length)
            buf.op(emitter.arch.ptr_ge_u)
            buf.br_if(1)
            emit_arc_op(emitter, buf, element, cur_loc, retain=retain)
            buf.add_ptr_const(cur_loc, cur_loc, elem_lay.stride)
            buf.add_ptr_const(idx_loc, idx_loc, 1)
            buf.br(0)
            buf.end()
            buf.end()
        case tir.EnumType():
            cases = tir.cases_of(concrete)
            if lay.tag_size == 0:
                walk_fields(tuple(f.type for f in cases[0][2]), lay.case_offsets[0])
                return
            tag_loc = alloc_local("i32")
            buf.load_i32_into(tag_loc, addr_loc, 0)
            for _, tag, fields in cases:
                if not any(emitter.layout_of(f.type).has_arc for f in fields):
                    continue
                buf.local_get(tag_loc)
                buf.i32_const(tag)
                buf.op(OP_I32_EQ)
                buf.if_()
                walk_fields(tuple(f.type for f in fields), lay.case_offsets[tag])
                buf.end()
        case _:
            pass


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

INTRINSICS: Mapping[str, bytes] = {
    "heap_base": b"\x23" + bytes((GLOBAL_HEAP_BASE,)) + b"\x0b",
    "heap_end": b"\x23" + bytes((GLOBAL_HEAP_END,)) + b"\x0b",
    "set_heap_end": b"\x20\x00\x24" + bytes((GLOBAL_HEAP_END,)) + b"\x0b",
    "free_head": b"\x23" + bytes((GLOBAL_FREE_HEAD,)) + b"\x0b",
    "set_free_head": b"\x20\x00\x24" + bytes((GLOBAL_FREE_HEAD,)) + b"\x0b",
    "memory_size": b"\x3f\x00\x0b",
    "memory_grow": b"\x20\x00\x40\x00\x0b",
    "trap": b"\x00\x0b",
    "id": b"\x20\x00\x0b",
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
