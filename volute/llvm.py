"""LLVM IR backend (`mir.Program -> LLVM IR + FFI C wrapper + C header`).

Emits opaque-pointer LLVM IR (`.ll`) with `tailcc` for internal Volute
functions and `ccc` for `extern def` calls and exported entrypoints, alongside
a thin `<entry>_ffi.c` wrapper for C struct-by-value `VoluteHostRef` returns
and `<entry>.h`.
"""

import re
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
        "volute_report_leaks",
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
)

HOST_REF_SIZE = mir.PTR_SIZE * 2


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
    arc_helpers: dict[tuple[mir.ArcPlan, bool], ir.Function] = field(
        default_factory=dict
    )
    ffi_wrappers: list[str] = field(default_factory=list)
    aggregate_results: set[str] = field(default_factory=set)
    never_callees: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.module = ir.Module(name="volute")
        self.module.triple = self.program.config.triple
        self.names = symbol_names(self.program)
        for fn in self.program.functions:
            if fn.ret_slot is not None:
                self.aggregate_results.add(fn.name)
            if fn.returns_never:
                self.never_callees.add(fn.name)
        for ext in self.program.externs:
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
                    llvm_scalar(decl.layout.scalar) if decl.storage == "scalar" else PTR
                )
            ret = llvm_return(fn.result_scalar)
            ir_fn = ir.Function(
                self.module, ir.FunctionType(ret, params), self.names[fn.name]
            )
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

    def arc_helper(self, plan: mir.ArcPlan, retain: bool) -> ir.Function:
        key = (plan, retain)
        if key in self.arc_helpers:
            return self.arc_helpers[key]
        name = f"volute_{'retain' if retain else 'drop'}_{len(self.arc_helpers)}"
        fn = ir.Function(self.module, ir.FunctionType(VOID, [PTR]), name)
        fn.linkage = "internal"
        fn.calling_convention = "tailcc"
        self.arc_helpers[key] = fn
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        base = fn.args[0]
        match plan:
            case mir.ArcWord():
                b.ret_void()
            case mir.ArcFields(fields=fields):
                for off, child in fields:
                    target = byte_gep(b, base, off)
                    b.call(self.arc_helper(child, retain), [target], cconv="tailcc")
                b.ret_void()
            case mir.ArcArray(length=n, stride=stride, element=child):
                child_fn = self.arc_helper(child, retain)
                loop_bb = fn.append_basic_block("loop")
                body_bb = fn.append_basic_block("body")
                done_bb = fn.append_basic_block("done")
                entry_bb = b.block
                assert entry_bb is not None
                b.branch(loop_bb)
                b.position_at_end(loop_bb)
                idx = b.phi(I64, name="i")
                idx.add_incoming(I64(0), entry_bb)
                cond = b.icmp_unsigned("<", idx, I64(n))
                b.cbranch(cond, body_bb, done_bb)
                b.position_at_end(body_bb)
                off_val = b.mul(idx, I64(stride))
                elem_ptr = opaque(b.gep(base, [off_val], source_etype=I8))
                b.call(child_fn, [elem_ptr], cconv="tailcc")
                nxt = b.add(idx, I64(1))
                idx.add_incoming(nxt, body_bb)
                b.branch(loop_bb)
                b.position_at_end(done_bb)
                b.ret_void()
            case mir.ArcCases(cases=cases):
                tag = b.load(base, typ=I32, align=4)
                done_bb = fn.append_basic_block("done")
                sw = b.switch(tag, done_bb)
                for case_tag, child in cases:
                    case_bb = fn.append_basic_block(f"case_{case_tag}")
                    sw.add_case(I32(case_tag), case_bb)
                    b.position_at_end(case_bb)
                    b.call(self.arc_helper(child, retain), [base], cconv="tailcc")
                    b.branch(done_bb)
                b.position_at_end(done_bb)
                b.ret_void()
        return fn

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
                ctrl = b.load(arg, typ=PTR, align=mir.PTR_SIZE)
                val = b.load(ctrl, typ=PTR, align=mir.PTR_SIZE)
                c_param_types.append(PTR)
                c_args.append(val)
            else:
                tag = b.load(arg, typ=I32, align=4)
                is_some = b.icmp_unsigned("!=", tag, I32(0))
                some_bb = wrapper.append_basic_block("opt_some")
                merge_bb = wrapper.append_basic_block("opt_merge")
                entry_bb = b.block
                assert entry_bb is not None
                b.cbranch(is_some, some_bb, merge_bb)
                b.position_at_end(some_bb)
                ctrl = b.load(
                    byte_gep(b, arg, abi.val_offset), typ=PTR, align=mir.PTR_SIZE
                )
                val = b.load(ctrl, typ=PTR, align=mir.PTR_SIZE)
                b.branch(merge_bb)
                b.position_at_end(merge_bb)
                phi = b.phi(PTR, name="opt_ref")
                phi.add_incoming(NULL_PTR, entry_bb)
                phi.add_incoming(val, some_bb)
                c_param_types.append(PTR)
                c_args.append(phi)

        if ref_result:
            assert out_arg is not None
            ffi_name = self._add_host_ref_ffi_wrapper(sym, ext.params)
            callee = self.declare_external(ffi_name, VOID, [PTR, *c_param_types])
            tmp = alloca_opaque(
                b, ir.ArrayType(I8, HOST_REF_SIZE), mir.PTR_SIZE, "host_ref"
            )
            b.call(callee, [tmp, *c_args])
            host_val = b.load(tmp, typ=PTR, align=mir.PTR_SIZE)
            is_null = b.icmp_unsigned("==", host_val, NULL_PTR)
            if isinstance(ext.result, mir.ExternOptionRef):
                null_bb = wrapper.append_basic_block("ret_none")
                some_bb = wrapper.append_basic_block("ret_some")
                b.cbranch(is_null, null_bb, some_bb)
                b.position_at_end(null_bb)
                b.store(I32(0), out_arg, align=4)
                b.ret_void()
                b.position_at_end(some_bb)
                b.store(I32(1), out_arg, align=4)
                out_offset = ext.result.val_offset
            else:
                trap_bb = wrapper.append_basic_block("null_trap")
                ok_bb = wrapper.append_basic_block("not_null")
                b.cbranch(is_null, trap_bb, ok_bb)
                b.position_at_end(trap_bb)
                b.call(self.trap_fn(), [])
                b.unreachable()
                b.position_at_end(ok_bb)
                out_offset = 0
            ctrl = b.call(
                self.volute_alloc_fn(),
                [I64(HOST_REF_SIZE), I64(mir.PTR_SIZE), self.c_string("host_ref")],
            )
            release_fn = b.load(
                byte_gep(b, tmp, mir.PTR_SIZE), typ=PTR, align=mir.PTR_SIZE
            )
            b.store(host_val, ctrl, align=mir.PTR_SIZE)
            b.store(release_fn, byte_gep(b, ctrl, mir.PTR_SIZE), align=mir.PTR_SIZE)
            b.store(ctrl, byte_gep(b, out_arg, out_offset), align=mir.PTR_SIZE)
            b.ret_void()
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
            if layout.arc is not None:
                b.call(self.arc_helper(layout.arc, False), [slot], cconv="tailcc")
        else:
            b.call(target, [])
            if main_fn.returns_never:
                b.unreachable()
                return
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
        for pid in self.fn.param_locals:
            self.param_vals[pid] = self.ir_fn.args[arg_idx]
            arg_idx += 1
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

    def _addr(self, lid: int, offset: int = 0) -> ir.Value:
        decl = self.fn.locals[lid]
        if decl.storage == "slot":
            base = self.param_vals[lid] if lid in self.param_vals else self.allocas[lid]
        else:
            base = self._val(lid)
        return byte_gep(self.b, base, offset)

    def _statements(self, stmts: tuple[mir.Stmt, ...]) -> None:
        loc = self.fn.locals
        b = self.b
        for stmt in stmts:
            if self._terminated():
                return
            match stmt:
                case mir.ConstScalar(d, value):
                    self._store_local(d, scalar_constant(value, loc[d].layout.scalar))
                case mir.ConstAddr(d, data, align):
                    self._store_local(d, self.emitter.constant(data, align))
                case mir.InitBytes(d, data, align):
                    if not any(data):
                        b.call(
                            self.emitter.memset_fn(),
                            [self._addr(d), I8(0), I64(len(data)), I1(0)],
                        )
                    else:
                        src = self.emitter.constant(data, align)
                        b.call(
                            self.emitter.memcpy_fn(),
                            [self._addr(d), src, I64(len(data)), I1(0)],
                        )
                case mir.CopyScalar(d, s):
                    self._store_local(d, self._val(s))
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
                case mir.OffsetAddr(d, s, off):
                    self._store_local(d, self._addr(s, off))
                case mir.IndexAddr(d, base, i, stride):
                    off = b.mul(self._val(i), I64(stride))
                    self._store_local(
                        d, opaque(b.gep(self._addr(base), [off], source_etype=I8))
                    )
                case mir.BoundsCheck(i, limit, literal):
                    lim = I64(limit) if literal else self._val(limit)
                    oob = b.icmp_unsigned(">=", self._val(i), lim)
                    self._trap_if(oob, "oob")
                case mir.LoadScalar(d, s, off):
                    p = self._addr(s, off)
                    if loc[d].layout.scalar == "ptr":
                        self._store_local(d, b.load(p, typ=PTR, align=mir.PTR_SIZE))
                    else:
                        prim = primitive(loc[d])
                        mem_ty, align = MEM_TYPES[prim]
                        raw = b.load(p, typ=mem_ty, align=align)
                        self._store_local(d, widen_int(b, raw, prim))
                case mir.CloneMem(d, s):
                    layout = loc[d].layout
                    if layout.size:
                        b.call(
                            self.emitter.memmove_fn(),
                            [self._addr(d), self._addr(s), I64(layout.size), I1(0)],
                        )
                    if layout.arc is not None:
                        b.call(
                            self.emitter.arc_helper(layout.arc, True),
                            [self._addr(d)],
                            cconv="tailcc",
                        )
                case mir.MakeFatPtr(d, data, length):
                    base = self._addr(d)
                    b.store(
                        self._val(data) if data is not None else NULL_PTR,
                        base,
                        align=mir.PTR_SIZE,
                    )
                    b.store(
                        self._val(length),
                        byte_gep(b, base, mir.PTR_SIZE),
                        align=mir.PTR_SIZE,
                    )
                    b.store(
                        NULL_PTR,
                        byte_gep(b, base, mir.PTR_SIZE * 2),
                        align=mir.PTR_SIZE,
                    )
                case mir.Assemble(d, tag, fields):
                    base = self._addr(d)
                    if tag is not None:
                        b.store(I32(tag), base, align=4)
                    for off, src in fields:
                        self._store_field(byte_gep(b, base, off), src)
                case mir.Drop(s):
                    plan = loc[s].layout.arc
                    assert plan is not None
                    b.call(
                        self.emitter.arc_helper(plan, False),
                        [self._addr(s)],
                        cconv="tailcc",
                    )
                case mir.Call(d, callee, args):
                    values: list[ir.Value] = [
                        self._addr(a) if loc[a].storage == "slot" else self._val(a)
                        for a in args
                    ]
                    if callee in self.emitter.aggregate_results:
                        assert d is not None
                        values.insert(0, self._addr(d))
                    target = self.emitter.funcs[callee]
                    cconv = target.calling_convention or None
                    res = b.call(target, values, cconv=cconv)
                    if callee in self.emitter.never_callees:
                        b.unreachable()
                    elif d is not None and callee not in self.emitter.aggregate_results:
                        self._store_local(d, res)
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

    def _store_field(self, dst: ir.Value, src: int) -> None:
        layout = self.fn.locals[src].layout
        if layout.scalar == "ptr":
            self.b.store(self._val(src), dst, align=mir.PTR_SIZE)
        elif layout.prim is not None:
            mem_ty, align = MEM_TYPES[layout.prim]
            self.b.store(
                narrow_mem(self.b, self._val(src), layout.prim, mem_ty),
                dst,
                align=align,
            )
        elif layout.size:
            self.b.call(
                self.emitter.memmove_fn(),
                [dst, self._addr(src), I64(layout.size), I1(0)],
            )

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


def local_scalar(decl: mir.LocalDecl) -> tuple[ir.Type, int]:
    if decl.storage == "scalar":
        assert decl.layout.scalar is not None
        return SCALAR_LAYOUT[decl.layout.scalar]
    return PTR, mir.PTR_SIZE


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
    # Reserve exported entrypoints before internal names so exports are never renamed.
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
