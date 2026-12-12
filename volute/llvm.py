"""LLVM IR backend (`mir.Program -> LLVM IR + FFI C wrapper + C header`).

Emits opaque-pointer LLVM IR (`.ll`) with `tailcc` for internal Volute
functions, `tail call tailcc` for guaranteed arbitrary-signature TCO and
constant-stack drops, stb-style Perceus `Arc<T>` / `Span<T>` / `VoluteHostRef`
layouts, COW `Span::set`, and `ccc` + `<entry>_ffi.c` for C FFI.
"""

import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field

from llvmlite import ir

from . import mir, vocab

__all__ = ["Unit", "emit"]


#
# Public API
#


@dataclass(frozen=True)
class Unit:
    """Emitted LLVM IR (`.ll`), C FFI wrappers (`_ffi.c`), and C header (`.h`)."""

    ir: str
    ffi: str
    header: str


def emit(program: mir.Program) -> Unit:
    """Emit LLVM IR, C FFI wrappers, and a public C header for `program`."""
    return Emitter(program).emit()


#
# LLVM primitive types and tables
#


I1 = ir.IntType(1)
I8 = ir.IntType(8)
I16 = ir.IntType(16)
I32 = ir.IntType(32)
I64 = ir.IntType(64)
F32 = ir.FloatType()
F64 = ir.DoubleType()
VOID = ir.VoidType()
PTR = ir.PointerType()
NULL_PTR = ir.Constant(PTR, None)

SCALAR_LAYOUT: Mapping[mir.ValType, tuple[ir.Type, int]] = {
    "i32": (I32, 4),
    "i64": (I64, 8),
    "f32": (F32, 4),
    "f64": (F64, 8),
    "ptr": (PTR, mir.PTR_SIZE),
}

MEM_TYPES: Mapping[vocab.PrimitiveType, tuple[ir.Type, int]] = {
    "Bool": (I8, 1),
    "Int8": (I8, 1),
    "UInt8": (I8, 1),
    "Int16": (I16, 2),
    "UInt16": (I16, 2),
    "Int32": (I32, 4),
    "UInt32": (I32, 4),
    "Int64": (I64, 8),
    "UInt64": (I64, 8),
    "USize": (I64, 8),
    "Float32": (F32, 4),
    "Float64": (F64, 8),
}

C_SCALAR_TYPES: Mapping[mir.ValType | None, str] = {
    None: "void",
    "i32": "uint32_t",
    "i64": "uint64_t",
    "f32": "float",
    "f64": "double",
    "ptr": "void *",
}

FLOAT_ORDERED_CMP: Mapping[vocab.BinaryOperator, str] = {
    "==": "==",
    "<": "<",
    "<=": "<=",
    ">": ">",
    ">=": ">=",
}

C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

C_KEYWORDS: frozenset[str] = frozenset(
    (
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "_Alignas",
        "_Alignof",
        "_Atomic",
        "_Bool",
        "_Complex",
        "_Generic",
        "_Imaginary",
        "_Noreturn",
        "_Static_assert",
        "_Thread_local",
    )
)

RESERVED_LINK_NAMES: frozenset[str] = frozenset(
    (
        "main",
        "volute_main",
        "volute_run",
        "volute_alloc",
        "volute_free",
        "volute_release_host_ref",
        "volute_report_leaks",
        "volute_drop_host_ref",
        "volute_drop_cont",
        "volute_fiber_suspend",
        "volute_task_start",
        "volute_task_run",
        "volute_cont_resume",
        "volute_cont_bind",
        "volute_cont_drop",
        "volute_drop_enter",
        "volute_drop_exit",
        "VoluteHostRef",
        "VoluteSpan",
    )
)

RESERVED_LINK_PREFIXES: tuple[str, ...] = (
    "volute_ffi_",
    "volute_const_",
    "volute_retain_",
    "volute_drop_",
    "volute_ext_",
    "volute_c_drop_",
    "volute_task_entry_",
    "volute_await_thunk_",
)

HOST_REF_SIZE = mir.PTR_SIZE * 2
HOST_REF_HEADER = mir.PTR_SIZE
LP_TY = ir.LiteralStructType([PTR, I32])


class PersonalityFunction(ir.Function):
    """`ir.Function` subclass that appends `personality ptr @...` when landing pads exist."""

    personality: str | None = None

    def descr_prototype(self, buf: list[str]) -> None:
        super().descr_prototype(buf)
        if self.personality and self.blocks:
            buf[-1] = buf[-1].rstrip("\n") + f' personality ptr @"{self.personality}"\n'


#
# Module emission
#


@dataclass
class Emitter:
    program: mir.Program
    module: ir.Module = field(init=False)
    names: dict[str, str] = field(init=False)
    funcs: dict[str, ir.Function] = field(default_factory=dict)
    extern_decls: dict[str, ir.Function] = field(default_factory=dict)
    host_sigs: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    ffi_by_sym: dict[str, str] = field(default_factory=dict)
    constants: dict[tuple[bytes, int], ir.GlobalVariable] = field(default_factory=dict)
    rc_helpers: dict[tuple[mir.RcPlan, bool], ir.Function] = field(default_factory=dict)
    arc_drop_fns: dict[int, ir.Function] = field(default_factory=dict)
    span_drop_fns: dict[int, ir.Function] = field(default_factory=dict)
    reuse_drop_fns: dict[int, ir.Function] = field(default_factory=dict)
    host_ref_drop_fn: ir.Function | None = None
    cont_drop_fn: ir.Function | None = None
    c_drop_thunks: dict[mir.RcPlan, ir.Function] = field(default_factory=dict)
    task_entry_thunks: dict[tuple[str, mir.Layout], ir.Function] = field(
        default_factory=dict
    )
    await_thunks: dict[
        tuple[str, tuple[mir.Layout, ...], tuple[int, ...]], ir.Function
    ] = field(default_factory=dict)
    ffi_wrappers: list[str] = field(default_factory=list)
    aggregate_results: set[str] = field(default_factory=set)
    extern_names: set[str] = field(default_factory=set)
    never_callees: set[str] = field(default_factory=set)
    noa_callees: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.module = ir.Module(name="volute")
        self.module.triple = self.program.config.triple
        self.names = symbol_names(self.program)
        for fn in self.program.functions:
            if fn.ret_slot is not None:
                self.aggregate_results.add(fn.name)
            if fn.returns_never:
                self.never_callees.add(fn.name)
            if fn.noa:
                self.noa_callees.add(fn.name)
        for ext in self.program.externs:
            self.extern_names.add(ext.name)
            if ext.returns_aggregate:
                self.aggregate_results.add(ext.name)
            if ext.returns_never:
                self.never_callees.add(ext.name)

    def emit(self) -> Unit:
        self._declare_functions()
        for ext in self.program.externs:
            self._emit_extern(ext)
        for fn in self.program.functions:
            FunctionEmitter(self, fn, self.funcs[fn.name]).emit()
        main_fn = next((f for f in self.program.functions if f.export == "main"), None)
        if main_fn is not None:
            self._emit_runner(main_fn)
        return Unit(
            ir=str(self.module),
            ffi=self._render_ffi(),
            header=self._render_header(main_fn),
        )

    def _declare_functions(self) -> None:
        for fn in self.program.functions:
            params: list[ir.Type] = []
            if fn.ret_slot is not None:
                params.append(PTR)
            for pid in fn.param_locals:
                decl = fn.locals[pid]
                params.append(
                    llvm_scalar(decl.layout.scalar)
                    if decl.storage == "scalar"
                    else agg_param_type(decl.layout)
                )
            ret = llvm_return(fn.result_scalar)
            ir_fn = PersonalityFunction(
                self.module, ir.FunctionType(ret, params), self.names[fn.name]
            )
            ir_fn.attributes.add("uwtable")
            if fn.export is None:
                ir_fn.linkage = "internal"
                ir_fn.calling_convention = "tailcc"
            self.funcs[fn.name] = ir_fn

        for ext in self.program.externs:
            params = [PTR] if ext.returns_aggregate else []
            for abi in ext.params:
                params.append(
                    llvm_scalar(abi.valtype)
                    if isinstance(abi, mir.ExternDirect)
                    else PTR
                )
            ret = (
                llvm_scalar(ext.result.valtype)
                if isinstance(ext.result, mir.ExternDirect)
                else PTR
                if isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
                else VOID
            )
            ir_fn = ir.Function(
                self.module, ir.FunctionType(ret, params), self.names[ext.name]
            )
            ir_fn.linkage = "internal"
            ir_fn.calling_convention = "tailcc"
            self.funcs[ext.name] = ir_fn

    def declare_external(
        self, name: str, ret: ir.Type, params: list[ir.Type]
    ) -> ir.Function:
        ftype = ir.FunctionType(ret, params)
        if name in self.extern_decls:
            existing = self.extern_decls[name]
            if existing.ftype != ftype:
                raise ValueError(f"incompatible extern declarations for {name!r}")
            return existing
        fn = ir.Function(self.module, ftype, name)
        self.extern_decls[name] = fn
        return fn

    def trap_fn(self) -> ir.Function:
        return self.declare_external("llvm.trap", VOID, [])

    def memcpy_fn(self) -> ir.Function:
        return self.declare_external("llvm.memcpy.p0.p0.i64", VOID, [PTR, PTR, I64, I1])

    def memmove_fn(self) -> ir.Function:
        return self.declare_external(
            "llvm.memmove.p0.p0.i64", VOID, [PTR, PTR, I64, I1]
        )

    def memset_fn(self) -> ir.Function:
        return self.declare_external("llvm.memset.p0.i64", VOID, [PTR, I8, I64, I1])

    def fptoint_sat_fn(
        self, signed: bool, dst_width: int, src_ty: ir.Type
    ) -> ir.Function:
        kind = "fptosi" if signed else "fptoui"
        src_name = "f32" if src_ty == F32 else "f64"
        return self.declare_external(
            f"llvm.{kind}.sat.i{dst_width}.{src_name}",
            ir.IntType(dst_width),
            [src_ty],
        )

    def volute_alloc_fn(self) -> ir.Function:
        return self.declare_external("volute_alloc", PTR, [I64, I64, PTR])

    def volute_free_fn(self) -> ir.Function:
        return self.declare_external("volute_free", VOID, [PTR])

    def volute_release_host_ref_fn(self) -> ir.Function:
        return self.declare_external("volute_release_host_ref", VOID, [PTR])

    def personality_symbol(self) -> str:
        return (
            "__gcc_personality_seh0"
            if self.program.config.os == "windows"
            else "__gcc_personality_v0"
        )

    def personality_fn(self) -> ir.Function:
        name = self.personality_symbol()
        if name not in self.extern_decls:
            fn = ir.Function(self.module, ir.FunctionType(I32, [], var_arg=True), name)
            self.extern_decls[name] = fn
        return self.extern_decls[name]

    def volute_fiber_suspend_fn(self) -> ir.Function:
        return self.declare_external("volute_fiber_suspend", VOID, [PTR, PTR, PTR, I64])

    def volute_task_start_fn(self) -> ir.Function:
        return self.declare_external(
            "volute_task_start", PTR, [PTR, I64, I64, I64, PTR, PTR]
        )

    def volute_task_run_fn(self) -> ir.Function:
        return self.declare_external("volute_task_run", VOID, [PTR])

    def volute_cont_resume_fn(self) -> ir.Function:
        return self.declare_external("volute_cont_resume", VOID, [PTR, PTR, I64, PTR])

    def volute_cont_bind_fn(self) -> ir.Function:
        return self.declare_external("volute_cont_bind", PTR, [PTR, PTR, I64, I64, PTR])

    def volute_cont_drop_fn(self) -> ir.Function:
        return self.declare_external("volute_cont_drop", VOID, [PTR])

    def volute_drop_enter_fn(self) -> ir.Function:
        return self.declare_external("volute_drop_enter", VOID, [PTR])

    def volute_drop_exit_fn(self) -> ir.Function:
        return self.declare_external("volute_drop_exit", VOID, [PTR])

    def constant(self, data: bytes, align: int) -> ir.GlobalVariable:
        key = (data, align)
        if key not in self.constants:
            arr_ty = ir.ArrayType(I8, len(data))
            gv = ir.GlobalVariable(
                self.module, arr_ty, f"volute_const_{len(self.constants)}"
            )
            gv.linkage = "private"
            gv.global_constant = True
            gv.unnamed_addr = True
            gv.align = align
            gv.initializer = ir.Constant(arr_ty, bytearray(data))
            gv.type = PTR
            self.constants[key] = gv
        return self.constants[key]

    def c_string(self, text: str) -> ir.GlobalVariable:
        return self.constant(text.encode("utf-8") + b"\x00", 1)

    def const_arc(self, b: ir.IRBuilder, content: bytes, box_id: int) -> ir.Value:
        """Return pointer to a static immortal `Arc<T>` payload (`rc = -1` in rodata)."""
        desc = self.program.boxes[box_id]
        pad = b"\x00" * (desc.header - mir.PTR_SIZE)
        raw = pad + struct.pack("<q", -1) + content
        gv = self.constant(raw, desc.header)
        return byte_gep(b, gv, desc.header)

    #
    # Perceus retain and static constant-stack drop helpers
    #

    def drop_arc_fn(self, box_id: int) -> ir.Function:
        if box_id in self.arc_drop_fns:
            return self.arc_drop_fns[box_id]
        desc = self.program.boxes[box_id]
        fn = ir.Function(
            self.module, ir.FunctionType(VOID, [PTR]), f"volute_drop_arc_{box_id}"
        )
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        fn.attributes.add("uwtable")
        self.arc_drop_fns[box_id] = fn

        b = ir.IRBuilder(fn.append_basic_block("entry"))
        payload_ptr = fn.args[0]
        check_bb = fn.append_basic_block("check")
        done_bb = fn.append_basic_block("done")
        b.cbranch(b.icmp_unsigned("!=", payload_ptr, NULL_PTR), check_bb, done_bb)

        b.position_at_end(check_bb)
        rc_ptr = byte_gep(b, payload_ptr, -mir.PTR_SIZE)
        rc = b.load(rc_ptr, typ=I64, align=mir.PTR_SIZE)
        free_bb = fn.append_basic_block("free")
        not_one_bb = fn.append_basic_block("not_one")
        dec_bb = fn.append_basic_block("dec")
        b.cbranch(b.icmp_unsigned("==", rc, I64(1)), free_bb, not_one_bb)

        b.position_at_end(not_one_bb)
        b.cbranch(b.icmp_signed(">", rc, I64(1)), dec_bb, done_bb)

        b.position_at_end(dec_bb)
        b.store(b.sub(rc, I64(1)), rc_ptr, align=mir.PTR_SIZE)
        b.branch(done_bb)

        b.position_at_end(done_bb)
        b.ret_void()

        b.position_at_end(free_bb)
        base = byte_gep(b, payload_ptr, -desc.header)
        self._emit_drop_then_free(fn, b, payload_ptr, desc.payload.rc, base)
        return fn

    def _emit_drop_then_free(
        self,
        fn: ir.Function,
        b: ir.IRBuilder,
        slot: ir.Value,
        plan: mir.RcPlan | None,
        base: ir.Value,
    ) -> None:
        """Drop `slot` and free `base`, using `tail call tailcc` on trailing `Arc<U>`."""
        match plan:
            case None:
                b.call(self.volute_free_fn(), [base])
                b.ret_void()
            case mir.RcArc(offset=off, box_id=next_id):
                # Load child pointer, free current box FIRST, then tail-call drop!
                nxt = b.load(byte_gep(b, slot, off), typ=PTR, align=mir.PTR_SIZE)
                b.call(self.volute_free_fn(), [base])
                b.call(self.drop_arc_fn(next_id), [nxt], cconv="tailcc", tail=True)
                b.ret_void()
            case mir.RcFields(fields=fields):
                tail_idx = self._pick_tail_drop_field(fields)
                for idx, (off, child) in enumerate(fields):
                    if idx != tail_idx:
                        b.call(
                            self.rc_helper(child, False),
                            [byte_gep(b, slot, off)],
                            cconv="tailcc",
                        )
                last_off, last_child = fields[tail_idx]
                self._emit_drop_then_free(
                    fn, b, byte_gep(b, slot, last_off), last_child, base
                )
            case mir.RcCases(cases=cases):
                tag = b.load(slot, typ=I32, align=4)
                default_bb = fn.append_basic_block("drop_default")
                sw = b.switch(tag, default_bb)
                for case_tag, child in cases:
                    case_bb = fn.append_basic_block(f"drop_case_{case_tag}")
                    sw.add_case(I32(case_tag), case_bb)
                    b.position_at_end(case_bb)
                    self._emit_drop_then_free(fn, b, slot, child, base)
                b.position_at_end(default_bb)
                b.call(self.volute_free_fn(), [base])
                b.ret_void()
            case _:
                b.call(self.rc_helper(plan, False), [slot], cconv="tailcc")
                b.call(self.volute_free_fn(), [base])
                b.ret_void()

    def _pick_tail_drop_field(self, fields: tuple[tuple[int, mir.RcPlan], ...]) -> int:
        """Pick the last `RcArc` field with no side-effecting drop after it, else the last field."""
        for idx in range(len(fields) - 1, -1, -1):
            child = fields[idx][1]
            if isinstance(child, mir.RcArc):
                return idx
            if self._has_side_effect_drop(child, set()):
                break
        return len(fields) - 1

    def _has_side_effect_drop(
        self, plan: mir.RcPlan | None, seen: set[tuple[str, int]]
    ) -> bool:
        match plan:
            case None:
                return False
            case mir.RcDrop() | mir.RcHostRef() | mir.RcCont() | mir.RcReuse():
                return True
            case mir.RcArc(box_id=bid):
                key = ("arc", bid)
                if key in seen:
                    return False
                seen.add(key)
                return self._has_side_effect_drop(
                    self.program.boxes[bid].payload.rc, seen
                )
            case mir.RcSpan(span_id=sid):
                key = ("span", sid)
                if key in seen:
                    return False
                seen.add(key)
                return self._has_side_effect_drop(
                    self.program.span_bufs[sid].element.rc, seen
                )
            case mir.RcFields(fields=fields):
                return any(self._has_side_effect_drop(c, seen) for _, c in fields)
            case mir.RcArray(element=elem):
                return self._has_side_effect_drop(elem, seen)
            case mir.RcCases(cases=cases):
                return any(self._has_side_effect_drop(c, seen) for _, c in cases)

    def drop_span_fn(self, span_id: int) -> ir.Function:
        if span_id in self.span_drop_fns:
            return self.span_drop_fns[span_id]
        desc = self.program.span_bufs[span_id]
        fn = ir.Function(
            self.module, ir.FunctionType(VOID, [PTR]), f"volute_drop_span_{span_id}"
        )
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        fn.attributes.add("uwtable")
        self.span_drop_fns[span_id] = fn

        b = ir.IRBuilder(fn.append_basic_block("entry"))
        box = fn.args[0]
        is_null = b.icmp_unsigned("==", box, NULL_PTR)
        done_bb = fn.append_basic_block("done")
        dec_bb = fn.append_basic_block("dec")
        b.cbranch(is_null, done_bb, dec_bb)

        b.position_at_end(done_bb)
        b.ret_void()

        b.position_at_end(dec_bb)
        rc_ptr = byte_gep(b, box, -mir.PTR_SIZE)
        rc = b.load(rc_ptr, typ=I64, align=mir.PTR_SIZE)
        new_rc = b.sub(rc, I64(1))
        b.store(new_rc, rc_ptr, align=mir.PTR_SIZE)
        free_bb = fn.append_basic_block("free")
        b.cbranch(b.icmp_unsigned("==", new_rc, I64(0)), free_bb, done_bb)

        b.position_at_end(free_bb)
        if desc.element.rc is not None and desc.element.size > 0:
            elem_drop = self.rc_helper(desc.element.rc, False)
            backing_len = b.load(
                byte_gep(b, box, -(mir.PTR_SIZE * 2)), typ=I64, align=mir.PTR_SIZE
            )
            loop_bb = fn.append_basic_block("loop")
            body_bb = fn.append_basic_block("body")
            after_bb = fn.append_basic_block("after_loop")
            b.branch(loop_bb)
            b.position_at_end(loop_bb)
            idx = b.phi(I64, name="i")
            idx.add_incoming(I64(0), free_bb)
            b.cbranch(b.icmp_unsigned("<", idx, backing_len), body_bb, after_bb)
            b.position_at_end(body_bb)
            off_val = b.mul(idx, I64(desc.element.size))
            elem_ptr = opaque(b.gep(box, [off_val], source_etype=I8))
            b.call(elem_drop, [elem_ptr], cconv="tailcc")
            nxt = b.add(idx, I64(1))
            idx.add_incoming(nxt, body_bb)
            b.branch(loop_bb)
            b.position_at_end(after_bb)
        base = byte_gep(b, box, -desc.header)
        b.call(self.volute_free_fn(), [base])
        b.ret_void()
        return fn

    def _stb_drop_fn(self, name: str, release_fn: ir.Function) -> ir.Function:
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR]), name)
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        fn.attributes.add("uwtable")
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        ctrl = fn.args[0]
        check_bb = fn.append_basic_block("check")
        free_bb = fn.append_basic_block("free")
        done_bb = fn.append_basic_block("done")
        b.cbranch(b.icmp_unsigned("!=", ctrl, NULL_PTR), check_bb, done_bb)

        b.position_at_end(check_bb)
        rc_ptr = byte_gep(b, ctrl, -HOST_REF_HEADER)
        rc = b.load(rc_ptr, typ=I64, align=mir.PTR_SIZE)
        new_rc = b.sub(rc, I64(1))
        b.store(new_rc, rc_ptr, align=mir.PTR_SIZE)
        b.cbranch(b.icmp_unsigned("==", new_rc, I64(0)), free_bb, done_bb)

        b.position_at_end(done_bb)
        b.ret_void()

        b.position_at_end(free_bb)
        b.call(release_fn, [ctrl])
        b.call(self.volute_free_fn(), [byte_gep(b, ctrl, -HOST_REF_HEADER)])
        b.ret_void()
        return fn

    def drop_host_ref_fn(self) -> ir.Function:
        if self.host_ref_drop_fn is None:
            self.host_ref_drop_fn = self._stb_drop_fn(
                "volute_drop_host_ref", self.volute_release_host_ref_fn()
            )
        return self.host_ref_drop_fn

    def drop_cont_fn(self) -> ir.Function:
        if self.cont_drop_fn is None:
            self.cont_drop_fn = self._stb_drop_fn(
                "volute_drop_cont", self.volute_cont_drop_fn()
            )
        return self.cont_drop_fn

    def drop_reuse_fn(self, box_id: int) -> ir.Function:
        header = self.program.boxes[box_id].header
        if header in self.reuse_drop_fns:
            return self.reuse_drop_fns[header]
        fn = ir.Function(
            self.module, ir.FunctionType(VOID, [PTR]), f"volute_drop_reuse_{header}"
        )
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        fn.attributes.add("uwtable")
        self.reuse_drop_fns[header] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        tok = fn.args[0]
        free_bb = fn.append_basic_block("free")
        done_bb = fn.append_basic_block("done")
        b.cbranch(b.icmp_unsigned("!=", tok, NULL_PTR), free_bb, done_bb)
        b.position_at_end(free_bb)
        b.call(self.volute_free_fn(), [byte_gep(b, tok, -header)])
        b.branch(done_bb)
        b.position_at_end(done_bb)
        b.ret_void()
        return fn

    def c_drop_thunk(self, plan: mir.RcPlan) -> ir.Function:
        """C-ABI (`ccc`) wrapper around a `tailcc` drop helper for fiber runtime cleanup."""
        if plan in self.c_drop_thunks:
            return self.c_drop_thunks[plan]
        name = f"volute_c_drop_{len(self.c_drop_thunks)}"
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR]), name)
        fn.linkage = "internal"
        fn.attributes.add("uwtable")
        self.c_drop_thunks[plan] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        b.call(self.rc_helper(plan, False), [fn.args[0]], cconv="tailcc")
        b.ret_void()
        return fn

    def task_entry_thunk(self, entry_fn: str, body_layout: mir.Layout) -> ir.Function:
        """C-ABI (`ccc`) wrapper that loads `body` from `ptr` and invokes `entry_fn(body)`."""
        key = (entry_fn, body_layout)
        if key in self.task_entry_thunks:
            return self.task_entry_thunks[key]
        name = f"volute_task_entry_{len(self.task_entry_thunks)}"
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR]), name)
        fn.linkage = "internal"
        fn.attributes.add("uwtable")
        self.task_entry_thunks[key] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        target = self.funcs[entry_fn]
        cconv = target.calling_convention or None
        args: list[ir.Value] = []
        if not body_layout.zero_size:
            args.append(load_packed_value(b, fn.args[0], body_layout))
        b.call(target, args, cconv=cconv)
        b.ret_void()
        return fn

    def await_thunk(
        self, callee: str, arg_layouts: tuple[mir.Layout, ...], offsets: tuple[int, ...]
    ) -> ir.Function:
        """C-ABI (`ccc`) thunk that unpacks `args` from suspended stack and calls `callee(*args, cont)`."""
        key = (callee, arg_layouts, offsets)
        if key in self.await_thunks:
            return self.await_thunks[key]
        name = f"volute_await_thunk_{len(self.await_thunks)}"
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR, PTR]), name)
        fn.linkage = "internal"
        fn.attributes.add("uwtable")
        self.await_thunks[key] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        args_ptr, cont_ptr = fn.args[0], fn.args[1]
        call_args = [
            load_packed_value(b, byte_gep(b, args_ptr, off), lay)
            for lay, off in zip(arg_layouts, offsets, strict=True)
        ]
        call_args.append(cont_ptr)
        target = self.funcs[callee]
        b.call(target, call_args, cconv=target.calling_convention or None)
        b.ret_void()
        return fn

    def rc_helper(self, plan: mir.RcPlan, retain: bool) -> ir.Function:
        key = (plan, retain)
        if key in self.rc_helpers:
            return self.rc_helpers[key]
        name = f"volute_{'retain' if retain else 'drop'}_{len(self.rc_helpers)}"
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR]), name)
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        fn.attributes.add("uwtable")
        self.rc_helpers[key] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        base = fn.args[0]
        match plan:
            case mir.RcArc(offset=off, box_id=bid, nullable=nullable):
                p = b.load(byte_gep(b, base, off), typ=PTR, align=mir.PTR_SIZE)
                if retain:
                    emit_inc_rc(fn, b, p, nullable=nullable, immortal=True)
                    b.ret_void()
                else:
                    b.call(self.drop_arc_fn(bid), [p], cconv="tailcc", tail=True)
                    b.ret_void()
            case mir.RcSpan(offset=off, span_id=sid):
                box = b.load(
                    byte_gep(b, base, off + mir.PTR_SIZE * 2),
                    typ=PTR,
                    align=mir.PTR_SIZE,
                )
                if retain:
                    emit_inc_rc(fn, b, box, nullable=True)
                    b.ret_void()
                else:
                    b.call(self.drop_span_fn(sid), [box], cconv="tailcc", tail=True)
                    b.ret_void()
            case mir.RcHostRef(offset=off, nullable=nullable):
                ctrl = b.load(byte_gep(b, base, off), typ=PTR, align=mir.PTR_SIZE)
                if retain:
                    emit_inc_rc(fn, b, ctrl, nullable=nullable)
                    b.ret_void()
                else:
                    b.call(self.drop_host_ref_fn(), [ctrl], cconv="tailcc", tail=True)
                    b.ret_void()
            case mir.RcCont(offset=off, nullable=nullable):
                cont = b.load(byte_gep(b, base, off), typ=PTR, align=mir.PTR_SIZE)
                if retain:
                    emit_inc_rc(fn, b, cont, nullable=nullable)
                    b.ret_void()
                else:
                    b.call(self.drop_cont_fn(), [cont], cconv="tailcc", tail=True)
                    b.ret_void()
            case mir.RcReuse(box_id=bid):
                assert not retain, "reuse tokens are linear and cannot be retained"
                tok = b.load(base, typ=PTR, align=mir.PTR_SIZE)
                b.call(self.drop_reuse_fn(bid), [tok], cconv="tailcc", tail=True)
                b.ret_void()
            case mir.RcDrop(drop_fn=drop_name, size=size, align=align, inner=inner):
                if retain:
                    if inner is not None:
                        b.call(
                            self.rc_helper(inner, True),
                            [base],
                            cconv="tailcc",
                            tail=True,
                        )
                    b.ret_void()
                else:
                    guard = alloca_opaque(
                        b,
                        ir.ArrayType(I8, mir.PTR_SIZE * 2),
                        mir.PTR_SIZE,
                        "drop_guard",
                    )
                    target = self.funcs[drop_name]
                    val = b.load(
                        base,
                        typ=agg_param_type(mir.Layout(size, align, None)),
                        align=align,
                    )
                    b.call(self.volute_drop_enter_fn(), [guard])
                    b.call(target, [val], cconv="tailcc")
                    b.call(self.volute_drop_exit_fn(), [guard])
                    b.ret_void()
            case mir.RcFields(fields=fields):
                for off, child in fields[:-1]:
                    b.call(
                        self.rc_helper(child, retain),
                        [byte_gep(b, base, off)],
                        cconv="tailcc",
                    )
                last_off, last_child = fields[-1]
                b.call(
                    self.rc_helper(last_child, retain),
                    [byte_gep(b, base, last_off)],
                    cconv="tailcc",
                    tail=True,
                )
                b.ret_void()
            case mir.RcArray(length=n, stride=stride, element=child):
                child_fn = self.rc_helper(child, retain)
                loop_bb = fn.append_basic_block("loop")
                body_bb = fn.append_basic_block("body")
                done_bb = fn.append_basic_block("done")
                entry_bb = b.block
                assert entry_bb is not None
                b.branch(loop_bb)
                b.position_at_end(loop_bb)
                idx = b.phi(I64, name="i")
                idx.add_incoming(I64(0), entry_bb)
                b.cbranch(b.icmp_unsigned("<", idx, I64(n)), body_bb, done_bb)
                b.position_at_end(body_bb)
                off_val = b.mul(idx, I64(stride))
                elem_ptr = opaque(b.gep(base, [off_val], source_etype=I8))
                b.call(child_fn, [elem_ptr], cconv="tailcc")
                nxt = b.add(idx, I64(1))
                idx.add_incoming(nxt, body_bb)
                b.branch(loop_bb)
                b.position_at_end(done_bb)
                b.ret_void()
            case mir.RcCases(cases=cases):
                tag = b.load(base, typ=I32, align=4)
                done_bb = fn.append_basic_block("done")
                sw = b.switch(tag, done_bb)
                for case_tag, child in cases:
                    case_bb = fn.append_basic_block(f"case_{case_tag}")
                    sw.add_case(I32(case_tag), case_bb)
                    b.position_at_end(case_bb)
                    b.call(
                        self.rc_helper(child, retain),
                        [base],
                        cconv="tailcc",
                        tail=True,
                    )
                    b.ret_void()
                b.position_at_end(done_bb)
                b.ret_void()
        return fn

    #
    # Extern FFI wrappers (`_ffi.c` + LLVM `ccc` shims)
    #

    def _register_host_sig(self, sym: str, ext: mir.ExternFunc) -> None:
        ref_result = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        ret_tag = (
            "host_ref"
            if ref_result
            else ext.result.valtype
            if isinstance(ext.result, mir.ExternDirect)
            else "void"
        )
        param_tags: list[str] = []
        if ext.returns_aggregate and not ref_result:
            param_tags.append("ptr")
        for abi in ext.params:
            param_tags.append(
                abi.valtype if isinstance(abi, mir.ExternDirect) else "ptr"
            )
        sig = (ret_tag, tuple(param_tags))
        existing = self.host_sigs.get(sym)
        if existing is not None and existing != sig:
            raise ValueError(f"incompatible extern declarations for {sym!r}")
        self.host_sigs[sym] = sig

    def _emit_extern(self, ext: mir.ExternFunc) -> None:
        sym = validate_link_name(ext.link_name)
        self._register_host_sig(sym, ext)
        wrapper = self.funcs[ext.name]
        b = ir.IRBuilder(wrapper.append_basic_block("entry"))
        ref_result = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        out_arg: ir.Value | None = wrapper.args[0] if ext.returns_aggregate else None
        raw_params = wrapper.args[1:] if ext.returns_aggregate else wrapper.args

        # Allocate host-ref return buffer in entry block for clean SROA.
        tmp = (
            alloca_opaque(b, ir.ArrayType(I8, HOST_REF_SIZE), mir.PTR_SIZE, "host_ref")
            if ref_result
            else None
        )

        c_param_types: list[ir.Type] = []
        c_args: list[ir.Value] = []
        if ext.returns_aggregate and not ref_result:
            assert out_arg is not None
            c_param_types.append(PTR)
            c_args.append(out_arg)

        for abi, arg in zip(ext.params, raw_params, strict=True):
            if isinstance(abi, mir.ExternDirect):
                c_param_types.append(llvm_scalar(abi.valtype))
                c_args.append(arg)
            elif isinstance(abi, mir.ExternRef):
                # `arg` is the stb-style `ptr` pointing directly to `VoluteHostRef`.
                val = b.load(arg, typ=PTR, align=mir.PTR_SIZE)
                c_param_types.append(PTR)
                c_args.append(val)
            else:
                # `Option<ExternStruct>` is a nullable `ptr` (`null` = `None`, non-null = `VoluteHostRef *`).
                is_some = b.icmp_unsigned("!=", arg, NULL_PTR)
                some_bb = wrapper.append_basic_block("opt_some")
                merge_bb = wrapper.append_basic_block("opt_merge")
                entry_bb = b.block
                assert entry_bb is not None
                b.cbranch(is_some, some_bb, merge_bb)
                b.position_at_end(some_bb)
                val = b.load(arg, typ=PTR, align=mir.PTR_SIZE)
                b.branch(merge_bb)
                b.position_at_end(merge_bb)
                phi = b.phi(PTR, name="opt_ref")
                phi.add_incoming(NULL_PTR, entry_bb)
                phi.add_incoming(val, some_bb)
                c_param_types.append(PTR)
                c_args.append(phi)

        if ref_result:
            assert tmp is not None
            ffi_name = self._add_host_ref_ffi_wrapper(sym, ext.params)
            callee = self.declare_external(ffi_name, VOID, [PTR, *c_param_types])
            b.call(callee, [tmp, *c_args])
            host_val = b.load(tmp, typ=PTR, align=mir.PTR_SIZE)
            is_null = b.icmp_unsigned("==", host_val, NULL_PTR)
            if isinstance(ext.result, mir.ExternOptionRef):
                null_bb = wrapper.append_basic_block("ret_none")
                some_bb = wrapper.append_basic_block("ret_some")
                b.cbranch(is_null, null_bb, some_bb)
                b.position_at_end(null_bb)
                b.ret(NULL_PTR)
                b.position_at_end(some_bb)
                b.ret(self._alloc_host_ref(b, host_val, tmp))
                return
            trap_bb = wrapper.append_basic_block("null_trap")
            ok_bb = wrapper.append_basic_block("not_null")
            b.cbranch(is_null, trap_bb, ok_bb)
            b.position_at_end(trap_bb)
            b.call(self.trap_fn(), [])
            b.unreachable()
            b.position_at_end(ok_bb)
            b.ret(self._alloc_host_ref(b, host_val, tmp))
            return

        c_ret = (
            llvm_scalar(ext.result.valtype)
            if isinstance(ext.result, mir.ExternDirect)
            else VOID
        )
        callee = self.declare_external(sym, c_ret, c_param_types)
        raw = b.call(callee, c_args)
        if ext.returns_never:
            b.call(self.trap_fn(), [])
            b.unreachable()
            return
        if isinstance(ext.result, mir.ExternDirect):
            b.ret(normalize_extern_result(b, raw, ext.result.prim))
        else:
            b.ret_void()

    def _alloc_host_ref(
        self, b: ir.IRBuilder, host_val: ir.Value, tmp: ir.Value
    ) -> ir.Value:
        base = b.call(
            self.volute_alloc_fn(),
            [
                I64(HOST_REF_HEADER + HOST_REF_SIZE),
                I64(mir.PTR_SIZE),
                self.c_string("host_ref"),
            ],
        )
        b.store(I64(1), base, align=mir.PTR_SIZE)
        ctrl = byte_gep(b, base, HOST_REF_HEADER)
        release_fn = b.load(byte_gep(b, tmp, mir.PTR_SIZE), typ=PTR, align=mir.PTR_SIZE)
        b.store(host_val, ctrl, align=mir.PTR_SIZE)
        b.store(release_fn, byte_gep(b, ctrl, mir.PTR_SIZE), align=mir.PTR_SIZE)
        return ctrl

    def _add_host_ref_ffi_wrapper(
        self, sym: str, params: tuple[mir.ExternAbi, ...]
    ) -> str:
        if sym in self.ffi_by_sym:
            return self.ffi_by_sym[sym]
        wrapper_name = f"volute_ffi_{len(self.ffi_wrappers)}"
        self.ffi_by_sym[sym] = wrapper_name
        c_params: list[str] = []
        c_args: list[str] = []
        for i, abi in enumerate(params):
            ty = (
                C_SCALAR_TYPES[abi.valtype]
                if isinstance(abi, mir.ExternDirect)
                else "void *"
            )
            c_params.append(f"{ty} a{i}")
            c_args.append(f"a{i}")
        ext_sig = ", ".join(c_params) if c_params else "void"
        wrap_sig = ", ".join(["VoluteHostRef *out", *c_params])
        call_args = ", ".join(c_args)
        self.ffi_wrappers.append(
            f"extern VoluteHostRef {sym}({ext_sig});\n"
            f"void {wrapper_name}({wrap_sig});\n"
            f"void {wrapper_name}({wrap_sig}) {{\n"
            f"    *out = {sym}({call_args});\n"
            f"}}\n"
        )
        return wrapper_name

    def _emit_runner(self, main_fn: mir.Function) -> None:
        runner = ir.Function(self.module, ir.FunctionType(VOID, []), "volute_run")
        b = ir.IRBuilder(runner.append_basic_block("entry"))
        target = self.funcs[main_fn.name]
        if main_fn.ret_slot is not None:
            layout = main_fn.locals[main_fn.ret_slot].layout
            slot = alloca_opaque(
                b, ir.ArrayType(I8, max(layout.size, 1)), layout.align, "res"
            )
            b.call(target, [slot])
            if main_fn.returns_never:
                b.unreachable()
                return
            if layout.rc is not None:
                b.call(self.rc_helper(layout.rc, False), [slot], cconv="tailcc")
        else:
            res = b.call(target, [])
            if main_fn.returns_never:
                b.unreachable()
                return
            if main_fn.result_rc is not None:
                # Drop any returned scalar RC value (`Arc<T>` or `ExternStruct`).
                slot = alloca_opaque(b, PTR, mir.PTR_SIZE, "res")
                b.store(res, slot, align=mir.PTR_SIZE)
                b.call(
                    self.rc_helper(main_fn.result_rc, False),
                    [slot],
                    cconv="tailcc",
                )
        b.ret_void()

    def _render_ffi(self) -> str:
        parts = ['#include "volute_runtime.h"\n']
        parts.extend(self.ffi_wrappers)
        return "\n".join(parts)

    def _render_header(self, main_fn: mir.Function | None) -> str:
        lines = [
            "#ifndef VOLUTE_MAIN_H",
            "#define VOLUTE_MAIN_H",
            "",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "",
        ]
        if main_fn is not None:
            name = self.names[main_fn.name]
            if main_fn.ret_slot is not None:
                layout = main_fn.locals[main_fn.ret_slot].layout
                lines.append(
                    f"typedef struct {{ _Alignas({layout.align}) unsigned char bytes[{max(layout.size, 1)}]; }} {name}_result;"
                )
                lines.append(f"void {name}({name}_result *out);")
            else:
                ret = C_SCALAR_TYPES[main_fn.result_scalar]
                lines.append(f"{ret} {name}(void);")
            lines.append("void volute_run(void);")
        lines.append("size_t volute_report_leaks(void);")
        lines.append("")
        lines.append("#endif")
        lines.append("")
        return "\n".join(lines)


#
# Function locals and MIR statements
#


@dataclass
class FunctionEmitter:
    emitter: Emitter
    fn: mir.Function
    ir_fn: ir.Function
    b: ir.IRBuilder = field(init=False)
    param_vals: dict[int, ir.Value] = field(default_factory=dict)
    allocas: dict[int, ir.AllocaInstr] = field(default_factory=dict)

    def emit(self) -> None:
        entry = self.ir_fn.append_basic_block("entry")
        self.b = ir.IRBuilder(entry)
        arg_idx = 0
        if self.fn.ret_slot is not None:
            self.param_vals[self.fn.ret_slot] = self.ir_fn.args[arg_idx]
            arg_idx += 1
        slot_params: list[tuple[int, ir.Value]] = []
        for pid in self.fn.param_locals:
            decl = self.fn.locals[pid]
            ir_arg = self.ir_fn.args[arg_idx]
            arg_idx += 1
            if decl.storage == "scalar":
                self.param_vals[pid] = ir_arg
            else:
                slot_params.append((pid, ir_arg))

        for decl in self.fn.locals:
            if decl.id in self.param_vals:
                continue
            name = f"l{decl.id}"
            if decl.storage == "slot":
                al = alloca_opaque(
                    self.b,
                    ir.ArrayType(I8, max(decl.layout.size, 1)),
                    decl.layout.align,
                    name,
                )
            else:
                ty, align = local_scalar(decl)
                al = alloca_opaque(self.b, ty, align, name)
            self.allocas[decl.id] = al

        for pid, ir_arg in slot_params:
            decl = self.fn.locals[pid]
            self.b.store(ir_arg, self.allocas[pid], align=decl.layout.align)

        self._statements(self.fn.body)
        if not self._terminated():
            if self.fn.returns_never or self.fn.result_scalar is not None:
                self.b.unreachable()
            else:
                self.b.ret_void()

    def _terminated(self) -> bool:
        assert self.b.block is not None
        return self.b.block.is_terminated

    def _val(self, lid: int) -> ir.Value:
        if lid in self.param_vals:
            return self.param_vals[lid]
        ty, align = local_scalar(self.fn.locals[lid])
        return self.b.load(self.allocas[lid], typ=ty, align=align)

    def _store_local(self, lid: int, value: ir.Value) -> None:
        _, align = local_scalar(self.fn.locals[lid])
        self.b.store(value, self.allocas[lid], align=align)

    def _slot(self, lid: int) -> ir.Value:
        if lid in self.param_vals:
            return self.param_vals[lid]
        return self.allocas[lid]

    def _statements(self, stmts: tuple[mir.Stmt, ...]) -> None:
        loc = self.fn.locals
        b = self.b
        for stmt in stmts:
            if self._terminated():
                return
            match stmt:
                case mir.ConstScalar(d, value):
                    self._store_local(d, scalar_constant(value, loc[d].layout.scalar))
                case mir.ConstBytes(d, content):
                    base = self._slot(d)
                    data_ptr: ir.Value = (
                        self.emitter.constant(content, 1) if content else NULL_PTR
                    )
                    b.store(data_ptr, base, align=mir.PTR_SIZE)
                    b.store(
                        I64(len(content)),
                        byte_gep(b, base, mir.PTR_SIZE),
                        align=mir.PTR_SIZE,
                    )
                    b.store(
                        NULL_PTR,
                        byte_gep(b, base, mir.PTR_SIZE * 2),
                        align=mir.PTR_SIZE,
                    )
                case mir.ConstArc(d, content, box_id):
                    self._store_local(d, self.emitter.const_arc(b, content, box_id))
                case mir.InitBytes(d, data, align):
                    if not any(data):
                        b.call(
                            self.emitter.memset_fn(),
                            [self._slot(d), I8(0), I64(len(data)), I1(0)],
                        )
                    else:
                        src = self.emitter.constant(data, align)
                        b.call(
                            self.emitter.memcpy_fn(),
                            [self._slot(d), src, I64(len(data)), I1(0)],
                        )
                case mir.Move(d, s):
                    if loc[d].storage == "scalar":
                        self._store_local(d, self._val(s))
                    elif loc[d].layout.size:
                        b.call(
                            self.emitter.memmove_fn(),
                            [
                                self._slot(d),
                                self._slot(s),
                                I64(loc[d].layout.size),
                                I1(0),
                            ],
                        )
                case mir.Dup(d, s):
                    layout = loc[d].layout
                    if loc[d].storage == "scalar":
                        val = self._val(s)
                        self._store_local(d, val)
                        if layout.rc is not None:
                            emit_inc_scalar_rc(self.ir_fn, b, val, layout.rc)
                    else:
                        if layout.size:
                            b.call(
                                self.emitter.memmove_fn(),
                                [self._slot(d), self._slot(s), I64(layout.size), I1(0)],
                            )
                        if layout.rc is not None:
                            b.call(
                                self.emitter.rc_helper(layout.rc, True),
                                [self._slot(d)],
                                cconv="tailcc",
                            )
                case mir.Drop(s):
                    self._emit_drop_local(s)
                case mir.Unary(d, op, s):
                    self._store_local(
                        d, emit_unary(b, op, primitive(loc[d]), self._val(s))
                    )
                case mir.Binary(d, op, left, right):
                    self._store_local(
                        d,
                        self._emit_binary(
                            op, primitive(loc[left]), self._val(left), self._val(right)
                        ),
                    )
                case mir.Convert(d, s):
                    self._store_local(
                        d,
                        self._emit_convert(
                            primitive(loc[s]), primitive(loc[d]), self._val(s)
                        ),
                    )
                case mir.LoadTag(d, s):
                    null_tag = loc[s].layout.nullable_null_tag
                    if null_tag is not None:
                        is_null = b.icmp_unsigned("==", self._val(s), NULL_PTR)
                        self._store_local(
                            d, b.select(is_null, I32(null_tag), I32(1 - null_tag))
                        )
                    else:
                        self._store_local(d, b.load(self._slot(s), typ=I32, align=4))
                case mir.Project(d, s, off):
                    if d is not None:
                        if loc[s].storage == "scalar":
                            val = self._val(s)
                            self._store_local(d, val)
                            dst_rc = loc[d].layout.rc
                            if dst_rc is not None:
                                emit_inc_scalar_rc(self.ir_fn, b, val, dst_rc)
                        else:
                            self._copy_and_retain(d, byte_gep(b, self._slot(s), off))
                case mir.IndexLoad(d, s, idx_lid, is_span, stride, arr_len):
                    idx = self._val(idx_lid)
                    if is_span:
                        assert s is not None
                        span_slot = self._slot(s)
                        limit = b.load(
                            byte_gep(b, span_slot, mir.PTR_SIZE),
                            typ=I64,
                            align=mir.PTR_SIZE,
                        )
                        self._trap_if(b.icmp_unsigned(">=", idx, limit), "oob")
                        if d is not None:
                            data_ptr = b.load(span_slot, typ=PTR, align=mir.PTR_SIZE)
                            elem_ptr = opaque(
                                b.gep(
                                    data_ptr,
                                    [b.mul(idx, I64(stride))],
                                    source_etype=I8,
                                )
                            )
                            self._copy_and_retain(d, elem_ptr)
                    else:
                        assert arr_len is not None
                        self._trap_if(b.icmp_unsigned(">=", idx, I64(arr_len)), "oob")
                        if d is not None and s is not None:
                            elem_ptr = opaque(
                                b.gep(
                                    self._slot(s),
                                    [b.mul(idx, I64(stride))],
                                    source_etype=I8,
                                )
                            )
                            self._copy_and_retain(d, elem_ptr)
                case mir.Assemble(d, tag, fields):
                    null_tag = loc[d].layout.nullable_null_tag
                    if null_tag is not None:
                        if tag == null_tag:
                            self._store_local(d, NULL_PTR)
                        else:
                            self._store_local(d, self._val(fields[0][1]))
                    else:
                        base = self._slot(d)
                        if tag is not None:
                            b.store(I32(tag), base, align=4)
                        for off, src in fields:
                            self._store_value(byte_gep(b, base, off), src)
                case mir.AllocArc(d, src, box_id, reuse):
                    self._emit_alloc_arc(d, src, box_id, reuse)
                case mir.LoadArc(d, src, _):
                    if d is not None:
                        self._copy_and_retain(d, self._val(src))
                case mir.TakeArc(d, tok, src, box_id):
                    self._emit_take_arc(d, tok, src, box_id)
                case mir.ArrayToSpan(d, src, length, span_id):
                    self._emit_array_to_span(d, src, length, span_id)
                case mir.SpanAlloc(d, count_lid, fill, span_id):
                    self._emit_span_alloc(d, count_lid, fill, span_id)
                case mir.SpanLen(d, s):
                    self._store_local(
                        d,
                        b.load(
                            byte_gep(b, self._slot(s), mir.PTR_SIZE),
                            typ=I64,
                            align=mir.PTR_SIZE,
                        ),
                    )
                case mir.SpanRaw(d, s):
                    self._store_local(
                        d, b.load(self._slot(s), typ=PTR, align=mir.PTR_SIZE)
                    )
                case mir.SpanSubspan(d, s, start_lid, len_lid, span_id):
                    self._emit_span_subspan(d, s, start_lid, len_lid, span_id)
                case mir.SpanSet(d, s, idx_lid, val_lid, span_id):
                    self._emit_span_set(d, s, idx_lid, val_lid, span_id)
                case mir.Call(d, callee, args, live_rc):
                    self._emit_call(d, callee, args, tail=False, live_rc=live_rc)
                case mir.TailCall(callee, args):
                    self._emit_call(self.fn.ret_slot, callee, args, tail=True)
                case mir.WriteArcHole(
                    next_out, out_ptr, box_id, tag, fields, hole_off, reuse
                ):
                    box = self._emit_alloc_arc_ptr(box_id, reuse)
                    if tag is not None:
                        b.store(I32(tag), box, align=4)
                    for off, src in fields:
                        self._store_value(byte_gep(b, box, off), src)
                    hole_ptr = byte_gep(b, box, hole_off)
                    b.store(NULL_PTR, hole_ptr, align=mir.PTR_SIZE)
                    b.store(box, self._val(out_ptr), align=mir.PTR_SIZE)
                    self._store_local(next_out, hole_ptr)
                case mir.StoreArc(out_ptr, src):
                    b.store(self._val(src), self._val(out_ptr), align=mir.PTR_SIZE)
                case mir.CallInto(d, callee, args, live_rc):
                    self._emit_call_into(d, callee, args, live_rc)
                case mir.Await(d, callee, args, live_rc, returns_never):
                    self._emit_await(d, callee, args, live_rc, returns_never)
                case mir.TaskStart(d, body, stack_size, entry_fn):
                    self._emit_task_start(d, body, stack_size, entry_fn)
                case mir.TaskRun(task, live_rc):
                    self._emit_task_run(task, live_rc)
                case mir.ContResume(cont, value, live_rc):
                    self._emit_cont_resume(cont, value, live_rc)
                case mir.ContBind(d, cont, value):
                    self._emit_cont_bind(d, cont, value)
                case mir.If(cond, yes, no):
                    self._emit_if(cond, yes, no)
                case mir.Return(s):
                    if s is None:
                        b.ret_void()
                    else:
                        b.ret(self._val(s))
                case mir.Unreachable():
                    b.call(self.emitter.trap_fn(), [])
                    b.unreachable()

    def _emit_drop_local(self, lid: int) -> None:
        decl = self.fn.locals[lid]
        plan = decl.layout.rc
        assert plan is not None
        b = self.b
        if decl.storage == "scalar":
            val = self._val(lid)
            match plan:
                case mir.RcArc(box_id=bid):
                    b.call(self.emitter.drop_arc_fn(bid), [val], cconv="tailcc")
                case mir.RcHostRef():
                    b.call(self.emitter.drop_host_ref_fn(), [val], cconv="tailcc")
                case mir.RcCont():
                    b.call(self.emitter.drop_cont_fn(), [val], cconv="tailcc")
                case mir.RcReuse(box_id=bid):
                    b.call(self.emitter.drop_reuse_fn(bid), [val], cconv="tailcc")
                case _:
                    raise AssertionError(f"unexpected scalar RcPlan {plan!r}")
        else:
            b.call(
                self.emitter.rc_helper(plan, False), [self._slot(lid)], cconv="tailcc"
            )

    def _alloc_box_payload(self, desc: mir.BoxDesc) -> ir.Value:
        base = self.b.call(
            self.emitter.volute_alloc_fn(),
            [
                I64(desc.header + desc.payload.size),
                I64(desc.header),
                self.emitter.c_string(desc.name),
            ],
        )
        return byte_gep(self.b, base, desc.header)

    def _emit_alloc_arc_ptr(self, box_id: int, reuse: int | None) -> ir.Value:
        """Obtain a fresh or reused `Arc<T>` payload pointer with `rc = 1`."""
        b = self.b
        desc = self.emitter.program.boxes[box_id]
        if reuse is None:
            payload_ptr = self._alloc_box_payload(desc)
        else:
            tok_val = self._val(reuse)
            reuse_bb = self.ir_fn.append_basic_block("arc_reuse")
            alloc_bb = self.ir_fn.append_basic_block("arc_alloc")
            init_bb = self.ir_fn.append_basic_block("arc_init")
            b.cbranch(b.icmp_unsigned("!=", tok_val, NULL_PTR), reuse_bb, alloc_bb)
            b.position_at_end(reuse_bb)
            b.branch(init_bb)
            b.position_at_end(alloc_bb)
            fresh = self._alloc_box_payload(desc)
            b.branch(init_bb)
            b.position_at_end(init_bb)
            phi = b.phi(PTR, name="arc_ptr")
            phi.add_incoming(tok_val, reuse_bb)
            phi.add_incoming(fresh, alloc_bb)
            payload_ptr = phi
        b.store(I64(1), byte_gep(b, payload_ptr, -mir.PTR_SIZE), align=mir.PTR_SIZE)
        return payload_ptr

    def _emit_alloc_arc(
        self, dst: int, src: int | None, box_id: int, reuse: int | None
    ) -> None:
        payload_ptr = self._emit_alloc_arc_ptr(box_id, reuse)
        if src is not None:
            self._store_value(payload_ptr, src)
        self._store_local(dst, payload_ptr)

    def _emit_take_arc(self, dst: int, tok: int | None, src: int, box_id: int) -> None:
        b = self.b
        desc = self.emitter.program.boxes[box_id]
        p = self._val(src)
        rc = b.load(byte_gep(b, p, -mir.PTR_SIZE), typ=I64, align=mir.PTR_SIZE)
        unique_bb = self.ir_fn.append_basic_block("take_unique")
        shared_bb = self.ir_fn.append_basic_block("take_shared")
        done_bb = self.ir_fn.append_basic_block("take_done")
        b.cbranch(b.icmp_unsigned("==", rc, I64(1)), unique_bb, shared_bb)

        b.position_at_end(unique_bb)
        self._copy_from_ptr(dst, p, retain=False)
        if tok is not None:
            self._store_local(tok, p)
        else:
            b.call(self.emitter.volute_free_fn(), [byte_gep(b, p, -desc.header)])
        b.branch(done_bb)

        b.position_at_end(shared_bb)
        self._copy_from_ptr(dst, p, retain=True)
        b.call(self.emitter.drop_arc_fn(box_id), [p], cconv="tailcc")
        if tok is not None:
            self._store_local(tok, NULL_PTR)
        b.branch(done_bb)

        b.position_at_end(done_bb)

    def _copy_and_retain(self, dst: int, src_ptr: ir.Value) -> None:
        self._copy_from_ptr(dst, src_ptr, retain=True)

    def _copy_from_ptr(self, dst: int, src_ptr: ir.Value, *, retain: bool) -> None:
        b = self.b
        decl = self.fn.locals[dst]
        layout = decl.layout
        if decl.storage == "scalar":
            if layout.scalar == "ptr":
                val = b.load(src_ptr, typ=PTR, align=mir.PTR_SIZE)
                self._store_local(dst, val)
                if retain and layout.rc is not None:
                    emit_inc_scalar_rc(self.ir_fn, b, val, layout.rc)
            else:
                prim = primitive(decl)
                mem_ty, align = MEM_TYPES[prim]
                raw = b.load(src_ptr, typ=mem_ty, align=align)
                self._store_local(dst, widen_int(b, raw, prim))
        else:
            if layout.size:
                b.call(
                    self.emitter.memmove_fn(),
                    [self._slot(dst), src_ptr, I64(layout.size), I1(0)],
                )
            if retain and layout.rc is not None:
                b.call(
                    self.emitter.rc_helper(layout.rc, True),
                    [self._slot(dst)],
                    cconv="tailcc",
                )

    def _store_value(self, dst_ptr: ir.Value, src: int) -> None:
        decl = self.fn.locals[src]
        layout = decl.layout
        if layout.scalar == "ptr":
            self.b.store(self._val(src), dst_ptr, align=mir.PTR_SIZE)
        elif layout.prim is not None:
            mem_ty, align = MEM_TYPES[layout.prim]
            self.b.store(
                narrow_mem(self.b, self._val(src), layout.prim, mem_ty),
                dst_ptr,
                align=align,
            )
        elif layout.size:
            self.b.call(
                self.emitter.memmove_fn(),
                [dst_ptr, self._slot(src), I64(layout.size), I1(0)],
            )

    def _alloc_span_buf(self, count: ir.Value, desc: mir.SpanBufDesc) -> ir.Value:
        b = self.b
        elem_size = desc.element.size
        # Overflow-safe byte count: `count <= (UINT64_MAX - header) / elem_size`.
        max_count = ((1 << 64) - 1 - desc.header) // elem_size
        self._trap_if(b.icmp_unsigned(">", count, I64(max_count)), "span_ovf")
        total = b.add(I64(desc.header), b.mul(count, I64(elem_size)))
        base = b.call(
            self.emitter.volute_alloc_fn(),
            [total, I64(desc.header), self.emitter.c_string(f"Span<{desc.name}>")],
        )
        box = byte_gep(b, base, desc.header)
        b.store(count, byte_gep(b, box, -(mir.PTR_SIZE * 2)), align=mir.PTR_SIZE)
        b.store(I64(1), byte_gep(b, box, -mir.PTR_SIZE), align=mir.PTR_SIZE)
        return box

    def _write_span_desc(
        self, dst: int, data: ir.Value, length: ir.Value, box: ir.Value
    ) -> None:
        base = self._slot(dst)
        self.b.store(data, base, align=mir.PTR_SIZE)
        self.b.store(length, byte_gep(self.b, base, mir.PTR_SIZE), align=mir.PTR_SIZE)
        self.b.store(box, byte_gep(self.b, base, mir.PTR_SIZE * 2), align=mir.PTR_SIZE)

    def _emit_array_to_span(
        self, dst: int, src: int | None, length: int, span_id: int
    ) -> None:
        desc = self.emitter.program.span_bufs[span_id]
        if length == 0 or desc.element.size == 0 or src is None:
            self._write_span_desc(dst, NULL_PTR, I64(length), NULL_PTR)
            return
        box = self._alloc_span_buf(I64(length), desc)
        self.b.call(
            self.emitter.memcpy_fn(),
            [box, self._slot(src), I64(length * desc.element.size), I1(0)],
        )
        self._write_span_desc(dst, box, I64(length), box)

    def _emit_span_alloc(
        self, dst: int, count_lid: int, fill: int | None, span_id: int
    ) -> None:
        b = self.b
        desc = self.emitter.program.span_bufs[span_id]
        count = self._val(count_lid)
        if desc.element.size == 0 or fill is None:
            self._write_span_desc(dst, NULL_PTR, count, NULL_PTR)
            return
        empty_bb = self.ir_fn.append_basic_block("salloc_empty")
        alloc_bb = self.ir_fn.append_basic_block("salloc_nonempty")
        done_bb = self.ir_fn.append_basic_block("salloc_done")
        b.cbranch(b.icmp_unsigned("==", count, I64(0)), empty_bb, alloc_bb)

        b.position_at_end(empty_bb)
        self._write_span_desc(dst, NULL_PTR, I64(0), NULL_PTR)
        b.branch(done_bb)

        b.position_at_end(alloc_bb)
        box = self._alloc_span_buf(count, desc)
        loop_bb = self.ir_fn.append_basic_block("salloc_loop")
        body_bb = self.ir_fn.append_basic_block("salloc_body")
        after_bb = self.ir_fn.append_basic_block("salloc_after")
        alloc_end = b.block
        assert alloc_end is not None
        b.branch(loop_bb)

        b.position_at_end(loop_bb)
        idx = b.phi(I64, name="i")
        idx.add_incoming(I64(0), alloc_end)
        b.cbranch(b.icmp_unsigned("<", idx, count), body_bb, after_bb)

        b.position_at_end(body_bb)
        elem_ptr = opaque(
            b.gep(box, [b.mul(idx, I64(desc.element.size))], source_etype=I8)
        )
        self._store_value(elem_ptr, fill)
        if desc.element.rc is not None:
            b.call(
                self.emitter.rc_helper(desc.element.rc, True),
                [elem_ptr],
                cconv="tailcc",
            )
        nxt = b.add(idx, I64(1))
        idx.add_incoming(nxt, body_bb)
        b.branch(loop_bb)

        b.position_at_end(after_bb)
        self._write_span_desc(dst, box, count, box)
        b.branch(done_bb)

        b.position_at_end(done_bb)

    def _emit_span_subspan(
        self, dst: int, src: int, start_lid: int, len_lid: int, span_id: int
    ) -> None:
        b = self.b
        desc = self.emitter.program.span_bufs[span_id]
        src_slot = self._slot(src)
        data = b.load(src_slot, typ=PTR, align=mir.PTR_SIZE)
        old_len = b.load(
            byte_gep(b, src_slot, mir.PTR_SIZE), typ=I64, align=mir.PTR_SIZE
        )
        box = b.load(
            byte_gep(b, src_slot, mir.PTR_SIZE * 2), typ=PTR, align=mir.PTR_SIZE
        )
        start = self._val(start_lid)
        length = self._val(len_lid)
        # Overflow-safe range check: `start <= old_len && length <= old_len - start`.
        bad_start = b.icmp_unsigned(">", start, old_len)
        rem = b.sub(old_len, start)
        bad_len = b.icmp_unsigned(">", length, rem)
        self._trap_if(b.or_(bad_start, bad_len), "subspan_oob")
        if desc.element.size == 0:
            self._write_span_desc(dst, NULL_PTR, length, NULL_PTR)
            return
        empty_bb = self.ir_fn.append_basic_block("sub_empty")
        nonempty_bb = self.ir_fn.append_basic_block("sub_nonempty")
        done_bb = self.ir_fn.append_basic_block("sub_done")
        b.cbranch(b.icmp_unsigned("==", length, I64(0)), empty_bb, nonempty_bb)

        b.position_at_end(empty_bb)
        b.call(self.emitter.drop_span_fn(span_id), [box], cconv="tailcc")
        self._write_span_desc(dst, NULL_PTR, I64(0), NULL_PTR)
        b.branch(done_bb)

        b.position_at_end(nonempty_bb)
        new_data = opaque(
            b.gep(data, [b.mul(start, I64(desc.element.size))], source_etype=I8)
        )
        self._write_span_desc(dst, new_data, length, box)
        b.branch(done_bb)

        b.position_at_end(done_bb)

    def _emit_span_set(
        self, dst: int, src: int, idx_lid: int, val_lid: int | None, span_id: int
    ) -> None:
        b = self.b
        desc = self.emitter.program.span_bufs[span_id]
        src_slot = self._slot(src)
        data = b.load(src_slot, typ=PTR, align=mir.PTR_SIZE)
        length = b.load(
            byte_gep(b, src_slot, mir.PTR_SIZE), typ=I64, align=mir.PTR_SIZE
        )
        box = b.load(
            byte_gep(b, src_slot, mir.PTR_SIZE * 2), typ=PTR, align=mir.PTR_SIZE
        )
        idx = self._val(idx_lid)
        self._trap_if(b.icmp_unsigned(">=", idx, length), "set_oob")
        if desc.element.size == 0 or val_lid is None:
            self._write_span_desc(dst, NULL_PTR, length, NULL_PTR)
            return

        # Check uniqueness: `box != null && *(i64 *)(box - 8) == 1`.
        check_rc_bb = self.ir_fn.append_basic_block("set_check_rc")
        unique_bb = self.ir_fn.append_basic_block("set_unique")
        cow_bb = self.ir_fn.append_basic_block("set_cow")
        done_bb = self.ir_fn.append_basic_block("set_done")
        b.cbranch(b.icmp_unsigned("!=", box, NULL_PTR), check_rc_bb, cow_bb)

        b.position_at_end(check_rc_bb)
        rc = b.load(byte_gep(b, box, -mir.PTR_SIZE), typ=I64, align=mir.PTR_SIZE)
        b.cbranch(b.icmp_unsigned("==", rc, I64(1)), unique_bb, cow_bb)

        # Unique fast path: drop old element at `data[idx]`, write `val` in place.
        b.position_at_end(unique_bb)
        elem_size = desc.element.size
        target_ptr = opaque(b.gep(data, [b.mul(idx, I64(elem_size))], source_etype=I8))
        if desc.element.rc is not None:
            b.call(
                self.emitter.rc_helper(desc.element.rc, False),
                [target_ptr],
                cconv="tailcc",
            )
        self._store_value(target_ptr, val_lid)
        self._write_span_desc(dst, data, length, box)
        b.branch(done_bb)

        # Shared / static slow path: allocate fresh tightly sized buffer, copy elements,
        # retain elements `j != idx`, write `val` at `idx`, release old `box`.
        b.position_at_end(cow_bb)
        fresh = self._alloc_span_buf(length, desc)
        byte_len = b.mul(length, I64(elem_size))
        b.call(self.emitter.memcpy_fn(), [fresh, data, byte_len, I1(0)])
        if desc.element.rc is not None:
            elem_ret = self.emitter.rc_helper(desc.element.rc, True)
            loop_bb = self.ir_fn.append_basic_block("cow_loop")
            body_bb = self.ir_fn.append_basic_block("cow_body")
            do_ret_bb = self.ir_fn.append_basic_block("cow_ret")
            step_bb = self.ir_fn.append_basic_block("cow_step")
            after_bb = self.ir_fn.append_basic_block("cow_after")
            cow_end = b.block
            assert cow_end is not None
            b.branch(loop_bb)

            b.position_at_end(loop_bb)
            j = b.phi(I64, name="j")
            j.add_incoming(I64(0), cow_end)
            b.cbranch(b.icmp_unsigned("<", j, length), body_bb, after_bb)

            b.position_at_end(body_bb)
            b.cbranch(b.icmp_unsigned("!=", j, idx), do_ret_bb, step_bb)

            b.position_at_end(do_ret_bb)
            jp = opaque(b.gep(fresh, [b.mul(j, I64(elem_size))], source_etype=I8))
            b.call(elem_ret, [jp], cconv="tailcc")
            b.branch(step_bb)

            b.position_at_end(step_bb)
            jnxt = b.add(j, I64(1))
            j.add_incoming(jnxt, step_bb)
            b.branch(loop_bb)
            b.position_at_end(after_bb)

        fresh_target = opaque(
            b.gep(fresh, [b.mul(idx, I64(elem_size))], source_etype=I8)
        )
        self._store_value(fresh_target, val_lid)
        b.call(self.emitter.drop_span_fn(span_id), [box], cconv="tailcc")
        self._write_span_desc(dst, fresh, length, fresh)
        b.branch(done_bb)

        b.position_at_end(done_bb)

    def _emit_unwindable_call(
        self,
        target: ir.Function,
        values: list[ir.Value],
        cconv: str | None,
        live_rc: tuple[int, ...],
    ) -> ir.CallInstr:
        if not live_rc:
            return self.b.call(target, values, cconv=cconv)
        assert isinstance(self.ir_fn, PersonalityFunction)
        self.emitter.personality_fn()
        self.ir_fn.personality = self.emitter.personality_symbol()
        normal_bb = self.ir_fn.append_basic_block("invoke_ok")
        unwind_bb = self.ir_fn.append_basic_block("invoke_lpad")
        res = self.b.invoke(target, values, normal_bb, unwind_bb, cconv=cconv)
        self.b.position_at_end(unwind_bb)
        lp = self.b.landingpad(LP_TY, cleanup=True)
        for lid in reversed(live_rc):
            self._emit_drop_local(lid)
        self.b.resume(lp)
        self.b.position_at_end(normal_bb)
        return res

    def _entry_alloca(self, typ: ir.Type, align: int, name: str) -> ir.AllocaInstr:
        """Emit a fixed stack `alloca` at the start of the function entry block."""
        cur = self.b.block
        assert cur is not None
        self.b.position_at_start(self.ir_fn.blocks[0])
        al = alloca_opaque(self.b, typ, align, name)
        self.b.position_at_end(cur)
        return al

    def _marshal_call_args(
        self, args: tuple[int, ...], *, is_extern: bool
    ) -> list[ir.Value]:
        b = self.b
        loc = self.fn.locals
        values: list[ir.Value] = []
        for a in args:
            decl = loc[a]
            if decl.storage == "scalar":
                values.append(self._val(a))
            elif is_extern:
                values.append(self._slot(a))
            else:
                values.append(
                    b.load(
                        self._slot(a),
                        typ=agg_param_type(decl.layout),
                        align=decl.layout.align,
                    )
                )
        return values

    def _emit_call(
        self,
        dst: int | None,
        callee: str,
        args: tuple[int, ...],
        *,
        tail: bool,
        live_rc: tuple[int, ...] = (),
    ) -> None:
        b = self.b
        is_extern = callee in self.emitter.extern_names
        values = self._marshal_call_args(args, is_extern=is_extern)
        if callee in self.emitter.aggregate_results:
            assert dst is not None
            values.insert(0, self._slot(dst))
        target = self.emitter.funcs[callee]
        cconv = target.calling_convention or None
        if tail:
            res = b.call(target, values, cconv=cconv, tail=True)
            if self.fn.result_scalar is not None:
                b.ret(res)
            else:
                b.ret_void()
            return
        if not is_extern and callee not in self.emitter.noa_callees and live_rc:
            res = self._emit_unwindable_call(target, values, cconv, live_rc)
        else:
            res = b.call(target, values, cconv=cconv)
        if callee in self.emitter.never_callees:
            b.unreachable()
        elif dst is not None and callee not in self.emitter.aggregate_results:
            self._store_local(dst, res)

    def _emit_call_into(
        self,
        dst: int,
        callee: str,
        args: tuple[int, ...],
        live_rc: tuple[int, ...],
    ) -> None:
        self.b.store(NULL_PTR, self.allocas[dst], align=mir.PTR_SIZE)
        values = [self.allocas[dst], *self._marshal_call_args(args, is_extern=False)]
        target = self.emitter.funcs[callee]
        cconv = target.calling_convention or None
        if callee in self.emitter.noa_callees:
            self.b.call(target, values, cconv=cconv)
        else:
            self._emit_unwindable_call(target, values, cconv, (*live_rc, dst))

    def _packed_value_ptr(self, lid: int | None) -> tuple[ir.Value, int, int]:
        """Return `(ptr, size, align)` holding `lid`'s packed memory representation."""
        if lid is None:
            return NULL_PTR, 0, 1
        decl = self.fn.locals[lid]
        lay = decl.layout
        if lay.size == 0:
            return NULL_PTR, 0, 1
        if decl.storage == "slot":
            return self._slot(lid), lay.size, lay.align
        buf = self._entry_alloca(ir.ArrayType(I8, lay.size), lay.align, "valbuf")
        self._store_value(buf, lid)
        return buf, lay.size, lay.align

    def _emit_await(
        self,
        dst: int | None,
        callee: str,
        args: tuple[int, ...],
        live_rc: tuple[int, ...],
        returns_never: bool,
    ) -> None:
        b = self.b
        arg_layouts = tuple(self.fn.locals[a].layout for a in args)
        offsets: list[int] = []
        offset, max_align = 0, 1
        for lay in arg_layouts:
            offset = mir.align_up(offset, lay.align)
            offsets.append(offset)
            offset += lay.size
            max_align = max(max_align, lay.align)
        total = mir.align_up(offset, max_align) if offset else 0
        if total > 0:
            args_buf: ir.Value = self._entry_alloca(
                ir.ArrayType(I8, total), max_align, "await_args"
            )
            for a, off in zip(args, offsets, strict=True):
                self._store_value(byte_gep(b, args_buf, off), a)
        else:
            args_buf = NULL_PTR
        thunk = self.emitter.await_thunk(callee, arg_layouts, tuple(offsets))
        value_size = self.fn.locals[dst].layout.size if dst is not None else 0
        resume_buf: ir.Value = NULL_PTR
        scalar_resume = False
        if dst is not None and value_size > 0:
            dst_decl = self.fn.locals[dst]
            if dst_decl.storage == "slot":
                resume_buf = self._slot(dst)
            else:
                resume_buf = self._entry_alloca(
                    ir.ArrayType(I8, value_size),
                    dst_decl.layout.align,
                    "await_res",
                )
                scalar_resume = True
        self._emit_unwindable_call(
            self.emitter.volute_fiber_suspend_fn(),
            [thunk, args_buf, resume_buf, I64(value_size)],
            None,
            live_rc,
        )
        if returns_never:
            self.b.unreachable()
            return
        if scalar_resume:
            assert dst is not None
            self._store_local(
                dst, load_packed_value(self.b, resume_buf, self.fn.locals[dst].layout)
            )

    def _emit_task_start(
        self, dst: int, body: int | None, stack_size: int, entry_fn: str
    ) -> None:
        body_layout = (
            self.fn.locals[body].layout if body is not None else mir.Layout(0, 1, None)
        )
        body_ptr, size, align = self._packed_value_ptr(body)
        entry_thunk = self.emitter.task_entry_thunk(entry_fn, body_layout)
        drop_thunk: ir.Value = (
            self.emitter.c_drop_thunk(body_layout.rc)
            if body_layout.rc is not None
            else NULL_PTR
        )
        res = self.b.call(
            self.emitter.volute_task_start_fn(),
            [
                body_ptr,
                I64(size),
                I64(align),
                self._val(stack_size),
                entry_thunk,
                drop_thunk,
            ],
        )
        self._store_local(dst, res)

    def _emit_task_run(self, task: int, live_rc: tuple[int, ...]) -> None:
        task_val = self._val(task)
        self._emit_unwindable_call(
            self.emitter.volute_task_run_fn(), [task_val], None, (*live_rc, task)
        )
        self._emit_drop_local(task)

    def _emit_cont_resume(
        self, cont: int, value: int | None, live_rc: tuple[int, ...]
    ) -> None:
        val_rc = self.fn.locals[value].layout.rc if value is not None else None
        val_ptr, size, _ = self._packed_value_ptr(value)
        drop_thunk: ir.Value = (
            self.emitter.c_drop_thunk(val_rc) if val_rc is not None else NULL_PTR
        )
        cont_val = self._val(cont)
        self._emit_unwindable_call(
            self.emitter.volute_cont_resume_fn(),
            [cont_val, val_ptr, I64(size), drop_thunk],
            None,
            (*live_rc, cont),
        )
        self._emit_drop_local(cont)

    def _emit_cont_bind(self, dst: int, cont: int, value: int | None) -> None:
        value_layout = (
            self.fn.locals[value].layout
            if value is not None
            else mir.Layout(0, 1, None)
        )
        val_ptr, size, align = self._packed_value_ptr(value)
        drop_thunk: ir.Value = (
            self.emitter.c_drop_thunk(value_layout.rc)
            if value_layout.rc is not None
            else NULL_PTR
        )
        cont_val = self._val(cont)
        res = self.b.call(
            self.emitter.volute_cont_bind_fn(),
            [cont_val, val_ptr, I64(size), I64(align), drop_thunk],
        )
        self._store_local(dst, res)
        self._emit_drop_local(cont)

    def _emit_if(
        self, cond: int, yes: tuple[mir.Stmt, ...], no: tuple[mir.Stmt, ...]
    ) -> None:
        b = self.b
        cond_i1 = b.icmp_unsigned("!=", self._val(cond), I32(0))
        then_bb = self.ir_fn.append_basic_block("if_then")
        else_bb = self.ir_fn.append_basic_block("if_else")
        b.cbranch(cond_i1, then_bb, else_bb)

        b.position_at_end(then_bb)
        self._statements(yes)
        then_end = b.block
        assert then_end is not None
        then_live = not then_end.is_terminated

        b.position_at_end(else_bb)
        self._statements(no)
        else_end = b.block
        assert else_end is not None
        else_live = not else_end.is_terminated

        if then_live or else_live:
            merge_bb = self.ir_fn.append_basic_block("if_end")
            if then_live:
                b.position_at_end(then_end)
                b.branch(merge_bb)
            if else_live:
                b.position_at_end(else_end)
                b.branch(merge_bb)
            b.position_at_end(merge_bb)

    def _trap_if(self, cond: ir.Value, label: str) -> None:
        trap_bb = self.ir_fn.append_basic_block(f"{label}_trap")
        ok_bb = self.ir_fn.append_basic_block(f"{label}_ok")
        self.b.cbranch(cond, trap_bb, ok_bb)
        self.b.position_at_end(trap_bb)
        self.b.call(self.emitter.trap_fn(), [])
        self.b.unreachable()
        self.b.position_at_end(ok_bb)

    def _emit_binary(
        self,
        op: vocab.BinaryOperator,
        ty: vocab.PrimitiveType,
        a: ir.Value,
        b_val: ir.Value,
    ) -> ir.Value:
        b = self.b
        if ty in vocab.FLOATS:
            match op:
                case "+":
                    return b.fadd(a, b_val)
                case "-":
                    return b.fsub(a, b_val)
                case "*":
                    return b.fmul(a, b_val)
                case "/":
                    return b.fdiv(a, b_val)
                case "!=":
                    return b.zext(b.fcmp_unordered("!=", a, b_val), I32)
                case _:
                    return b.zext(b.fcmp_ordered(FLOAT_ORDERED_CMP[op], a, b_val), I32)

        width = int_width(ty)
        signed = ty in vocab.SIGNED
        aw = to_native_int(b, a, width)
        bw = to_native_int(b, b_val, width)
        int_ty = ir.IntType(width)
        match op:
            case "+":
                return widen_int(b, b.add(aw, bw), ty)
            case "-":
                return widen_int(b, b.sub(aw, bw), ty)
            case "*":
                return widen_int(b, b.mul(aw, bw), ty)
            case "&":
                return widen_int(b, b.and_(aw, bw), ty)
            case "|":
                return widen_int(b, b.or_(aw, bw), ty)
            case "^":
                return widen_int(b, b.xor(aw, bw), ty)
            case "<<":
                amt = b.and_(bw, int_ty(width - 1))
                return widen_int(b, b.shl(aw, amt), ty)
            case ">>":
                amt = b.and_(bw, int_ty(width - 1))
                shifted = b.ashr(aw, amt) if signed else b.lshr(aw, amt)
                return widen_int(b, shifted, ty)
            case "==" | "!=":
                return b.zext(b.icmp_unsigned(op, aw, bw), I32)
            case "<" | "<=" | ">" | ">=":
                cmp = (
                    b.icmp_signed(op, aw, bw) if signed else b.icmp_unsigned(op, aw, bw)
                )
                return b.zext(cmp, I32)
            case "/" | "%":
                return self._emit_int_div(op, ty, aw, bw, width, signed)

    def _emit_int_div(
        self,
        op: vocab.BinaryOperator,
        ty: vocab.PrimitiveType,
        aw: ir.Value,
        bw: ir.Value,
        width: int,
        signed: bool,
    ) -> ir.Value:
        b = self.b
        int_ty = ir.IntType(width)
        is_zero = b.icmp_unsigned("==", bw, int_ty(0))
        if not signed:
            self._trap_if(is_zero, "div0")
            res = b.udiv(aw, bw) if op == "/" else b.urem(aw, bw)
            return widen_int(b, res, ty)
        min_val = int_ty(1 << (width - 1))
        neg_one = int_ty((1 << width) - 1)
        is_min_neg1 = b.and_(
            b.icmp_unsigned("==", aw, min_val),
            b.icmp_unsigned("==", bw, neg_one),
        )
        if op == "/":
            self._trap_if(b.or_(is_zero, is_min_neg1), "div")
            return widen_int(b, b.sdiv(aw, bw), ty)
        # Signed `MIN % -1` is 0; substitute denominator 1 to avoid LLVM `srem` UB.
        self._trap_if(is_zero, "rem0")
        safe_b = b.select(is_min_neg1, int_ty(1), bw)
        return widen_int(b, b.srem(aw, safe_b), ty)

    def _emit_convert(
        self, src: vocab.PrimitiveType, dst: vocab.PrimitiveType, val: ir.Value
    ) -> ir.Value:
        if src == dst:
            return val
        b = self.b
        if src in vocab.FLOATS and dst in vocab.FLOATS:
            return b.fpext(val, F64) if dst == "Float64" else b.fptrunc(val, F32)
        if src in vocab.FLOATS:
            dst_w = int_width(dst)
            sat_fn = self.emitter.fptoint_sat_fn(dst in vocab.SIGNED, dst_w, val.type)
            return widen_int(b, b.call(sat_fn, [val]), dst)
        src_w = int_width(src)
        native = to_native_int(b, val, src_w)
        if dst in vocab.FLOATS:
            dst_ty = F32 if dst == "Float32" else F64
            return (
                b.sitofp(native, dst_ty)
                if src in vocab.SIGNED
                else b.uitofp(native, dst_ty)
            )
        dst_w = int_width(dst)
        dst_ty = ir.IntType(dst_w)
        if dst_w < src_w:
            converted: ir.Value = b.trunc(native, dst_ty)
        elif dst_w > src_w:
            converted = (
                b.sext(native, dst_ty)
                if src in vocab.SIGNED
                else b.zext(native, dst_ty)
            )
        else:
            converted = native
        return widen_int(b, converted, dst)


#
# Shared helpers
#


def llvm_scalar(vt: mir.ValType | None) -> ir.Type:
    assert vt is not None
    return SCALAR_LAYOUT[vt][0]


def llvm_return(vt: mir.ValType | None) -> ir.Type:
    return VOID if vt is None else SCALAR_LAYOUT[vt][0]


def agg_param_type(layout: mir.Layout) -> ir.Type:
    """Word-chunked LLVM array type for passing aggregates by value across `tailcc`."""
    word_bytes = min(layout.align, mir.PTR_SIZE)
    assert layout.size > 0 and layout.size % word_bytes == 0
    return ir.ArrayType(ir.IntType(word_bytes * 8), layout.size // word_bytes)


def local_scalar(decl: mir.LocalDecl) -> tuple[ir.Type, int]:
    assert decl.storage == "scalar" and decl.layout.scalar is not None
    return SCALAR_LAYOUT[decl.layout.scalar]


def opaque(val: ir.Value) -> ir.Value:
    val.type = PTR
    return val


def alloca_opaque(
    b: ir.IRBuilder, ty: ir.Type, align: int, name: str
) -> ir.AllocaInstr:
    al = b.alloca(ty, name=name)
    al.align = align
    al.type = PTR
    return al


def byte_gep(b: ir.IRBuilder, base: ir.Value, offset: int) -> ir.Value:
    return base if offset == 0 else opaque(b.gep(base, [I64(offset)], source_etype=I8))


def load_packed_value(b: ir.IRBuilder, ptr: ir.Value, layout: mir.Layout) -> ir.Value:
    """Load a Volute value from its natural C memory representation into an SSA value."""
    if layout.scalar == "ptr":
        return b.load(ptr, typ=PTR, align=mir.PTR_SIZE)
    if layout.prim is not None:
        mem_ty, align = MEM_TYPES[layout.prim]
        return widen_int(b, b.load(ptr, typ=mem_ty, align=align), layout.prim)
    return b.load(ptr, typ=agg_param_type(layout), align=layout.align)


def emit_inc_scalar_rc(
    fn: ir.Function, b: ir.IRBuilder, box: ir.Value, plan: mir.RcPlan
) -> None:
    match plan:
        case mir.RcArc(nullable=nullable):
            emit_inc_rc(fn, b, box, nullable=nullable, immortal=True)
        case mir.RcHostRef(nullable=nullable) | mir.RcCont(nullable=nullable):
            emit_inc_rc(fn, b, box, nullable=nullable, immortal=False)
        case _:
            raise AssertionError(f"unexpected scalar RcPlan {plan!r}")


def emit_inc_rc(
    fn: ir.Function,
    b: ir.IRBuilder,
    box: ir.Value,
    *,
    nullable: bool,
    immortal: bool = False,
) -> None:
    done_bb: ir.Block | None = None
    if nullable:
        inc_bb = fn.append_basic_block("rc_inc")
        done_bb = fn.append_basic_block("rc_done")
        b.cbranch(b.icmp_unsigned("!=", box, NULL_PTR), inc_bb, done_bb)
        b.position_at_end(inc_bb)
    rc_ptr = byte_gep(b, box, -mir.PTR_SIZE)
    rc = b.load(rc_ptr, typ=I64, align=mir.PTR_SIZE)
    if immortal:
        store_bb = fn.append_basic_block("rc_store")
        if done_bb is None:
            done_bb = fn.append_basic_block("rc_done")
        b.cbranch(b.icmp_signed(">", rc, I64(0)), store_bb, done_bb)
        b.position_at_end(store_bb)
    b.store(b.add(rc, I64(1)), rc_ptr, align=mir.PTR_SIZE)
    if done_bb is not None:
        b.branch(done_bb)
        b.position_at_end(done_bb)


def primitive(local: mir.LocalDecl) -> vocab.PrimitiveType:
    assert local.layout.prim is not None
    return local.layout.prim


def int_width(prim: vocab.PrimitiveType) -> int:
    return 1 if prim == "Bool" else vocab.int_bits(prim)


def scalar_constant(value: int | float | bool, vt: mir.ValType | None) -> ir.Value:
    match vt:
        case "i32":
            return I32(int(value) & 0xFFFFFFFF)
        case "i64":
            return I64(int(value) & 0xFFFFFFFFFFFFFFFF)
        case "f32":
            return F32(float(value))
        case "f64":
            return F64(float(value))
        case "ptr":
            assert int(value) == 0
            return NULL_PTR
        case None:
            raise AssertionError("zero-size scalar constant")


def to_native_int(b: ir.IRBuilder, val: ir.Value, width: int) -> ir.Value:
    return val if width >= 32 else b.trunc(val, ir.IntType(width))


def widen_int(b: ir.IRBuilder, val: ir.Value, prim: vocab.PrimitiveType) -> ir.Value:
    if prim in vocab.FLOATS or int_width(prim) >= 32:
        return val
    return b.sext(val, I32) if prim in vocab.SIGNED else b.zext(val, I32)


def narrow_mem(
    b: ir.IRBuilder, val: ir.Value, prim: vocab.PrimitiveType, mem_ty: ir.Type
) -> ir.Value:
    if prim in vocab.FLOATS or int_width(prim) >= 32:
        return val
    return b.trunc(val, mem_ty)


def emit_unary(
    b: ir.IRBuilder,
    op: vocab.UnaryOperator,
    ty: vocab.PrimitiveType,
    val: ir.Value,
) -> ir.Value:
    match op:
        case "-":
            if ty in vocab.FLOATS:
                return b.fneg(val)
            w = int_width(ty)
            return widen_int(b, b.sub(ir.IntType(w)(0), to_native_int(b, val, w)), ty)
        case "!":
            return b.xor(val, I32(1))
        case "~":
            w = int_width(ty)
            int_ty = ir.IntType(w)
            return widen_int(
                b, b.xor(to_native_int(b, val, w), int_ty((1 << w) - 1)), ty
            )


def normalize_extern_result(
    b: ir.IRBuilder, raw: ir.Value, prim: vocab.PrimitiveType | None
) -> ir.Value:
    if prim is None or prim in vocab.FLOATS:
        return raw
    if prim == "Bool":
        return b.zext(b.icmp_unsigned("!=", raw, I32(0)), I32)
    w = int_width(prim)
    if w >= 32:
        return raw
    return widen_int(b, to_native_int(b, raw, w), prim)


def symbol_names(program: mir.Program) -> dict[str, str]:
    used: set[str] = set(RESERVED_LINK_NAMES)
    for ext in program.externs:
        used.add(validate_link_name(ext.link_name))
    names: dict[str, str] = {}
    for fn in program.functions:
        if fn.export is not None:
            sym = f"volute_{fn.export}"
            names[fn.name] = sym
            used.add(sym)
    for fn in program.functions:
        if fn.export is None:
            names[fn.name] = reserve_name(f"volute_{sanitize(fn.name)}", used)
    for ext in program.externs:
        names[ext.name] = reserve_name(f"volute_ext_{sanitize(ext.name)}", used)
    return names


def reserve_name(base: str, used: set[str]) -> str:
    candidate = base
    n = 1
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def sanitize(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return cleaned or "fn"


def validate_link_name(name: str) -> str:
    if not C_IDENTIFIER.fullmatch(name) or name in C_KEYWORDS:
        raise ValueError(f"extern link name {name!r} is not a valid C identifier")
    if name in RESERVED_LINK_NAMES or name.startswith(RESERVED_LINK_PREFIXES):
        raise ValueError(f"extern link name {name!r} is reserved by the Volute runtime")
    return name
