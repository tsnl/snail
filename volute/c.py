"""Emit C11 and its public C ABI from specialized, ownership-checked MIR."""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from hashlib import sha256

from . import mir, vocab
from .c_writer import CWriter, c_string, prototype
from .excepts import InternalError

__all__ = ["Emitter", "FunctionEmitter", "Unit", "emit"]


#
# Public API
#


@dataclass(frozen=True)
class Unit:
    source: str
    header: str


def emit(program: mir.Program) -> Unit:
    return Emitter(program).emit()


#
# Translation unit, public symbols, and host ABI
#


@dataclass
class Emitter:
    program: mir.Program
    names: dict[str, str] = field(default_factory=dict, init=False)
    aggregate_results: set[str] = field(default_factory=set, init=False)
    typed_aggregate_exports: dict[str, str] = field(default_factory=dict, init=False)
    constants: dict[tuple[bytes, int], str] = field(default_factory=dict, init=False)
    helpers: dict[str, str] = field(default_factory=dict, init=False)
    arc_helpers: dict[tuple[mir.ArcPlan, bool], str] = field(
        default_factory=dict, init=False
    )
    drop_ids: dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for f in (
            *self.program.functions,
            *self.program.intrinsics,
            *self.program.externs,
        ):
            stem = re.sub(r"[^A-Za-z0-9]+", "_", f.name).strip("_")
            name = f"vl_fn{len(self.names)}_{stem}"
            if isinstance(f, mir.Function) and f.export:
                name = "volute_main" if f.export == "main" else link_name(f.export)
            self.names[f.name] = name
            aggregate = (
                f.ret_slot is not None
                if isinstance(f, mir.Function)
                else f.returns_aggregate
            )
            if aggregate:
                self.aggregate_results.add(f.name)
                if isinstance(f, mir.Function) and f.export:
                    self.typed_aggregate_exports[f.name] = f"{name}_result"

    def header(self) -> str:
        public: dict[str, str] = {}
        for ext in self.program.externs:
            name = link_name(ext.link_name)
            signature = host_signature(ext)
            if name in public and public[name] != signature:
                raise ValueError(f"incompatible C declarations for {name}")
            public[name] = signature
        for fn in self.program.functions:
            if fn.export is None:
                continue
            name = self.names[fn.name]
            declarations: list[tuple[str, str]] = []
            if fn.ret_slot is not None:
                layout = fn.locals[fn.ret_slot].layout
                result = f"{name}_result"
                declarations.append(
                    (
                        result,
                        f"typedef struct {{ _Alignas({layout.align}) unsigned char bytes[{layout.size}]; }} {result}",
                    )
                )
            declarations.append((name, self.signature(fn)))
            if fn.ret_slot is not None:
                layout = fn.locals[fn.ret_slot].layout
                if layout.arc is not None:
                    declarations.append(
                        (f"{name}_drop_result", drop_result_signature(name))
                    )
            for symbol, declaration in declarations:
                if symbol in public:
                    raise ValueError(f"duplicate C symbol {symbol}")
                public[symbol] = declaration
        body_w = CWriter()
        body_w.line(HOST_TYPES)
        for decl in public.values():
            body_w.stmt(decl)
        if any(f.export == "main" for f in self.program.functions):
            body_w.stmt("void volute_run(void)")
        body_w.stmt("size_t volute_report_leaks(void)")
        body = body_w.render().rstrip("\n")
        guard = "VOLUTE_H_" + sha256(body.encode()).hexdigest()[:16].upper()
        w = CWriter()
        w.line(f"#ifndef {guard}")
        w.line(f"#define {guard}")
        w.line(body)
        w.line("#endif")
        return w.render()

    def emit(self) -> Unit:
        hdr = self.header()
        has_alloc = any(i.link_name == "heap_alloc" for i in self.program.intrinsics)
        has_drop = any(i.link_name == "call_drop" for i in self.program.intrinsics)

        # Emit bodies first so constants, ARC helpers, and drop IDs are populated.
        bodies = CWriter()
        for intr in self.program.intrinsics:
            self.emit_intrinsic(bodies, intr)
            bodies.blank()
        for ext in self.program.externs:
            self.emit_extern(bodies, ext)
            bodies.blank()
        for fn in self.program.functions:
            FunctionEmitter(self, fn).emit(bodies)
            bodies.blank()
        for fn in self.program.functions:
            if fn.export == "main":
                self.emit_runner(bodies, fn)
                bodies.blank()
            if fn.export is not None and fn.ret_slot is not None:
                plan = fn.locals[fn.ret_slot].layout.arc
                if plan is not None:
                    drop = self.arc_helper(plan, False)
                    with bodies.block(drop_result_signature(self.names[fn.name])):
                        bodies.stmt(f"{drop}((uintptr_t)result)")
                    bodies.blank()

        w = CWriter()
        w.line(hdr.rstrip("\n"))
        w.blank()
        w.line('#include "volute_runtime.h"')
        w.blank()
        w.stmt(
            f'_Static_assert(sizeof(uintptr_t) == {vocab.ptr_bytes(self.program.arch)}, "wrong target pointer width")'
        )
        if has_alloc:
            w.blank()
            self.emit_type_table(w)
        if self.constants:
            w.blank()
            for (data, align), name in self.constants.items():
                values = ", ".join(str(b) for b in data)
                w.stmt(
                    f"static _Alignas({align}) const unsigned char {name}[{len(data)}] = {{{values}}}"
                )
        if has_drop:
            w.blank()
            w.stmt("static void vl_call_drop(uintptr_t p, uint32_t id)")
        if self.helpers:
            w.blank()
            for name in self.helpers:
                w.stmt(f"static void {name}(uintptr_t p)")
        if self.program.functions:
            w.blank()
            for fn in self.program.functions:
                w.stmt(self.signature(fn))
        for helper in self.helpers.values():
            w.blank()
            w.line(helper)
        if has_drop:
            w.blank()
            self.emit_drop_dispatcher(w)
        if bodies.lines:
            w.blank()
            w.line(bodies.render().rstrip("\n"))
        return Unit(source=w.render(), header=hdr)

    def emit_type_table(self, w: CWriter) -> None:
        names = ", ".join(c_string(n) for n in self.program.type_names) or '""'
        count = len(self.program.type_names)
        w.stmt(f"static const char *const vl_type_names[] = {{{names}}}")
        with w.block(
            "static inline uintptr_t vl_alloc_typed(uintptr_t size, uintptr_t align, uint32_t type_id)"
        ):
            w.stmt(
                f'const char *name = type_id < {count}u ? vl_type_names[type_id] : "unknown"'
            )
            w.stmt("return vl_alloc(size, align, name)")

    def emit_drop_dispatcher(self, w: CWriter) -> None:
        with w.block("static void vl_call_drop(uintptr_t p, uint32_t id)"):
            if not self.drop_ids:
                w.stmt("(void)p; (void)id; abort()")
                return
            with w.block("switch (id)"):
                for name, idx in self.drop_ids.items():
                    w.line(f"case {idx}u: {name}(p); break;")
                w.line("default: abort();")

    def constant(self, data: bytes, align: int) -> str:
        key = (data, align)
        if key not in self.constants:
            self.constants[key] = f"vl_const{len(self.constants)}"
        return f"(uintptr_t){self.constants[key]}"

    def signature(self, fn: mir.Function) -> str:
        linkage = "" if fn.export is not None else "static "
        ret_type = c_type(fn.result_scalar)
        params: list[str] = []
        if fn.ret_slot is not None:
            out_name = local_name(fn.locals[fn.ret_slot])
            if fn.export is not None:
                params.append(f"{self.names[fn.name]}_result *{out_name}")
            else:
                params.append(f"uintptr_t {out_name}")
        for pid in fn.param_locals:
            decl = fn.locals[pid]
            ty = c_type(decl.layout.scalar) if decl.storage == "scalar" else "uintptr_t"
            params.append(f"{ty} {local_name(decl)}")
        return prototype(linkage + ret_type, self.names[fn.name], params)

    def emit_runner(self, w: CWriter, fn: mir.Function) -> None:
        name = self.names[fn.name]
        with w.block("void volute_run(void)"):
            if fn.ret_slot is not None:
                layout = fn.locals[fn.ret_slot].layout
                w.stmt(f"{name}_result res")
                w.stmt(f"{name}(&res)")
                if layout.arc is not None:
                    w.stmt(f"{name}_drop_result(&res)")
            else:
                w.stmt(f"(void){name}()")

    def emit_intrinsic(self, w: CWriter, intr: mir.IntrinsicFunc) -> None:
        params = (["uintptr_t out"] if intr.returns_aggregate else []) + [
            f"{c_type(t)} a{i}" for i, t in enumerate(intr.params)
        ]
        sig = prototype("static " + c_type(intr.result), self.names[intr.name], params)
        with w.block(sig):
            match intr.link_name:
                case "heap_alloc":
                    w.stmt("return vl_alloc_typed(a0, a1, a2)")
                case "heap_free":
                    w.stmt("vl_free(a0)")
                case "mem_copy":
                    w.stmt("vl_copy(a0, a1, a2)")
                case "mem_fill":
                    w.stmt("vl_fill(a0, a1, a2)")
                case "f32_bits" | "f64_bits":
                    w.stmt(f"{c_type(intr.result)} bits")
                    w.stmt("memcpy(&bits, &a0, sizeof bits)")
                    w.stmt("return bits")
                case "store2" | "store3":
                    for i in range(len(intr.params)):
                        w.stmt(f"vl_put_word(out + {i} * sizeof(uintptr_t), a{i})")
                case "call_drop":
                    w.stmt("vl_call_drop(a0, a1)")
                case "span_drop_fn":
                    assert intr.span_drop is not None
                    align, stride, plan = intr.span_drop
                    drop = self.arc_helper(plan, False)
                    name = f"vl_span_drop{len(self.helpers)}"
                    prefix = max(vocab.ptr_bytes(self.program.arch), align)
                    hw = CWriter()
                    with hw.block(f"static void {name}(uintptr_t p)"):
                        hw.stmt("uintptr_t count = vl_get_word(p)")
                        hw.stmt(
                            f"for (uintptr_t i = 0; i < count; ++i) {drop}(p + {prefix} + i * {stride})"
                        )
                    self.helpers[name] = hw.render().rstrip("\n")
                    w.stmt(f"return {self.drop_index(name)}u")
                case _:
                    raise InternalError(f"unknown C intrinsic {intr.link_name!r}")

    def emit_extern(self, w: CWriter, ext: mir.ExternFunc) -> None:
        params = ["uintptr_t out"] if ext.returns_aggregate else []
        args: list[str] = []
        ref_result = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        if ext.returns_aggregate and not ref_result:
            args.append("out")
        for i, abi in enumerate(ext.params):
            arg = f"a{i}"
            if isinstance(abi, mir.ExternDirect):
                params.append(f"{c_type(abi.valtype)} {arg}")
            else:
                params.append(f"uintptr_t {arg}")
                offset = abi.val_offset if isinstance(abi, mir.ExternOptionRef) else 0
                ref = f"vl_get_ref(vl_get_word({arg} + {offset}) + {mir.ARC_HEADER_SIZE}).value"
                arg = (
                    f"(vl_get_u32({arg}) ? {ref} : NULL)"
                    if isinstance(abi, mir.ExternOptionRef)
                    else ref
                )
            args.append(arg)
        raw = f"{link_name(ext.link_name)}({', '.join(args)})"
        result = (
            c_type(ext.result.valtype)
            if isinstance(ext.result, mir.ExternDirect)
            else "void"
        )
        sig = prototype("static " + result, self.names[ext.name], params)
        with w.block(sig):
            if isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef):
                hw = CWriter()
                with hw.block("static void vl_release_host(uintptr_t p)"):
                    hw.stmt("VoluteHostRef r = vl_get_ref(p)")
                    hw.stmt("if (r.release) r.release(r.value)")
                self.helpers["vl_release_host"] = hw.render().rstrip("\n")
                w.stmt(f"VoluteHostRef r = {raw}")
                offset = 0
                if isinstance(ext.result, mir.ExternOptionRef):
                    offset = ext.result.val_offset
                    w.stmt("vl_put_u32(out, r.value != NULL)")
                    w.stmt("if (!r.value) return")
                else:
                    w.stmt("if (!r.value) abort()")
                alloc = self.names["prelude.arc.Arc.alloc"]
                index = self.drop_index("vl_release_host")
                w.stmt(
                    f"uintptr_t ctrl = {alloc}(sizeof r, _Alignof(VoluteHostRef), {index}u, {ext.result.type_id}u)"
                )
                w.stmt(f"vl_put_ref(ctrl + {mir.ARC_HEADER_SIZE}, r)")
                w.stmt(f"vl_put_word(out + {offset}, ctrl)")
            elif isinstance(ext.result, mir.ExternDirect):
                w.stmt(f"return {wrap_extern_result(raw, ext.result.prim)}")
            else:
                w.stmt(raw)

    def drop_index(self, name: str) -> int:
        if name not in self.drop_ids:
            self.drop_ids[name] = 1 + len(self.drop_ids)
        return self.drop_ids[name]

    def arc_helper(self, plan: mir.ArcPlan, retain: bool) -> str:
        key = (plan, retain)
        if key in self.arc_helpers:
            return self.arc_helpers[key]
        name = f"vl_{'retain' if retain else 'drop'}{len(self.arc_helpers)}"
        self.arc_helpers[key] = name
        w = CWriter()
        with w.block(f"static void {name}(uintptr_t p)"):
            match plan:
                case mir.ArcWord(offset=off, weak=weak):
                    operation = "retain" if retain else "release"
                    kind = "weak" if weak else "strong"
                    action = self.names[f"prelude.arc.Arc.{operation}_{kind}"]
                    w.stmt(f"{action}(vl_get_word(p + {off}))")
                case mir.ArcFields(fields=fields):
                    for off, child in fields:
                        w.stmt(f"{self.arc_helper(child, retain)}(p + {off})")
                case mir.ArcArray(length=n, stride=stride, element=child):
                    op = self.arc_helper(child, retain)
                    w.stmt(
                        f"for (uintptr_t i = 0; i < {n}; ++i) {op}(p + i * {stride})"
                    )
                case mir.ArcCases(cases=cases):
                    with w.block("switch (vl_get_u32(p))"):
                        for tag, child in cases:
                            w.line(
                                f"case {tag}u: {self.arc_helper(child, retain)}(p); break;"
                            )
        self.helpers[name] = w.render().rstrip("\n")
        return name


#
# Function locals and MIR statements
#


@dataclass
class FunctionEmitter:
    module: Emitter
    fn: mir.Function
    used_breaks: set[int] = field(default_factory=set, init=False)
    used_continues: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self._collect_labels(self.fn.body)

    def _collect_labels(self, stmts: Iterable[mir.Stmt]) -> None:
        for stmt in stmts:
            match stmt:
                case mir.Break(label):
                    self.used_breaks.add(label)
                case mir.Continue(label):
                    self.used_continues.add(label)
                case mir.If(_, yes, no):
                    self._collect_labels(yes)
                    self._collect_labels(no)
                case mir.Loop(_, body):
                    self._collect_labels(body)
                case _:
                    pass

    def emit(self, w: CWriter) -> None:
        params = {*self.fn.param_locals, self.fn.ret_slot}
        with w.block(self.module.signature(self.fn)):
            for decl in self.fn.locals:
                if decl.id not in params:
                    w.stmt(self.declaration(decl))
            self.statements(w, self.fn.body)

    def declaration(self, local: mir.LocalDecl) -> str:
        name = self.value(local.id)
        if local.storage == "slot":
            return f"_Alignas({local.layout.align}) unsigned char {name}[{max(local.layout.size, 1)}]"
        ty = c_type(local.layout.scalar) if local.storage == "scalar" else "uintptr_t"
        return f"{ty} {name}"

    def value(self, local: int) -> str:
        return local_name(self.fn.locals[local])

    def address(self, local: int, offset: int = 0) -> str:
        decl = self.fn.locals[local]
        base = self.value(local)
        if decl.storage == "slot" or (
            self.fn.export is not None and local == self.fn.ret_slot
        ):
            base = f"(uintptr_t){base}"
        if decl.storage == "arc":
            offset += max(mir.ARC_HEADER_SIZE, decl.layout.align)
        return f"({base} + {offset})" if offset else base

    def statements(self, w: CWriter, stmts: Iterable[mir.Stmt]) -> None:
        for stmt in stmts:
            self.statement(w, stmt)

    def statement(self, w: CWriter, stmt: mir.Stmt) -> None:
        v, addr = self.value, self.address
        loc = self.fn.locals
        mod = self.module
        match stmt:
            case mir.ConstScalar(d, val):
                w.stmt(f"{v(d)} = {constant(val, loc[d].layout.scalar)}")
            case mir.ConstAddr(d, data, align):
                w.stmt(f"{v(d)} = {mod.constant(data, align)}")
            case mir.InitBytes(d, data, align):
                if any(data):
                    w.stmt(
                        f"vl_copy({addr(d)}, {mod.constant(data, align)}, {len(data)})"
                    )
                else:
                    w.stmt(f"vl_fill({addr(d)}, 0, {len(data)})")
            case mir.CopyScalar(d, s):
                w.stmt(f"{v(d)} = {v(s)}")
            case mir.Unary(d, op, s):
                w.stmt(f"{v(d)} = {narrow(f'{op}{v(s)}', primitive(loc[d]))}")
            case mir.Binary(d, op, a, b):
                expr = binary(op, primitive(loc[a]), v(a), v(b), mod.program.arch)
                w.stmt(f"{v(d)} = {expr}")
            case mir.Convert(d, s):
                expr = convert(
                    primitive(loc[s]), primitive(loc[d]), v(s), mod.program.arch
                )
                w.stmt(f"{v(d)} = {expr}")
            case mir.OffsetAddr(d, s, off):
                w.stmt(f"{v(d)} = {addr(s, off)}")
            case mir.IndexAddr(d, base, i, stride):
                w.stmt(f"{v(d)} = {addr(base)} + (uintptr_t){v(i)} * {stride}")
            case mir.BoundsCheck(i, limit, literal):
                w.stmt(f"if ({v(i)} >= {limit if literal else v(limit)}) abort()")
            case mir.LoadScalar(d, s, off):
                ty = primitive(loc[d])
                w.stmt(f"{v(d)} = {narrow(f'vl_get_{MEMORY[ty]}({addr(s, off)})', ty)}")
            case mir.StoreScalar(d, s, off):
                w.stmt(f"vl_put_{MEMORY[primitive(loc[s])]}({addr(d, off)}, {v(s)})")
            case mir.CloneMem(d, s):
                layout = loc[d].layout
                w.stmt(f"vl_copy({addr(d)}, {addr(s)}, {layout.size})")
                if layout.arc is not None:
                    w.stmt(f"{mod.arc_helper(layout.arc, True)}({addr(d)})")
            case mir.OverwriteMem(d, s):
                layout = loc[s].layout
                if layout.arc is not None:
                    w.stmt(f"{mod.arc_helper(layout.arc, False)}({addr(d)})")
                w.stmt(f"vl_copy({addr(d)}, {addr(s)}, {layout.size})")
            case mir.BoxArc(d, s, type_id):
                layout = loc[d].layout
                index = (
                    0
                    if layout.arc is None
                    else mod.drop_index(mod.arc_helper(layout.arc, False))
                )
                alloc = mod.names["prelude.arc.Arc.alloc"]
                w.stmt(
                    f"{v(d)} = {alloc}({layout.size}, {layout.align}, {index}u, {type_id}u)"
                )
                if s is not None:
                    self.store_value(w, addr(d), s)
            case mir.RetainCtrl(d, s):
                w.stmt(f"{v(d)} = {v(s)}")
                w.stmt(f"{mod.names['prelude.arc.Arc.retain_strong']}({v(d)})")
            case mir.ExtractCtrl(d, s, off, data):
                if data is not None:
                    w.stmt(f"{v(data)} = vl_get_word({addr(s)})")
                w.stmt(f"{v(d)} = vl_get_word({addr(s, off)})")
            case mir.MakeFatPtr(d, data, ctrl, length):
                words = [data, ctrl] if length is None else [data, length, ctrl]
                for i, word in enumerate(words):
                    w.stmt(
                        f"vl_put_word({addr(d, i * vocab.ptr_bytes(mod.program.arch))}, {v(word) if word is not None else '0'})"
                    )
            case mir.Assemble(d, tag, fields):
                if tag is not None:
                    w.stmt(f"vl_put_u32({addr(d)}, {tag}u)")
                for off, s in fields:
                    self.store_value(w, addr(d, off), s)
            case mir.Drop(s):
                if loc[s].storage == "arc":
                    w.stmt(f"{mod.names['prelude.arc.Arc.release_strong']}({v(s)})")
                else:
                    plan = loc[s].layout.arc
                    assert plan is not None
                    w.stmt(f"{mod.arc_helper(plan, False)}({addr(s)})")
            case mir.Call(d, callee, args):
                values = [addr(a) if loc[a].storage == "slot" else v(a) for a in args]
                prefix = ""
                if callee in mod.aggregate_results:
                    assert d is not None
                    out_arg = addr(d)
                    if callee in mod.typed_aggregate_exports:
                        out_arg = f"({mod.typed_aggregate_exports[callee]} *){out_arg}"
                    values.insert(0, out_arg)
                elif d is not None:
                    prefix = f"{v(d)} = "
                w.stmt(f"{prefix}{mod.names[callee]}({', '.join(values)})")
            case mir.If(cond, yes, no):
                with w.block(f"if ({v(cond)})"):
                    self.statements(w, yes)
                if no:
                    with w.else_block():
                        self.statements(w, no)
            case mir.Loop(label, body):
                with w.block("for (;;)"):
                    if label in self.used_continues:
                        w.label(f"vl_continue{label}")
                    self.statements(w, body)
                if label in self.used_breaks:
                    w.label(f"vl_break{label}")
            case mir.Break(label):
                w.stmt(f"goto vl_break{label}")
            case mir.Continue(label):
                w.stmt(f"goto vl_continue{label}")
            case mir.Return(s):
                w.stmt("return" if s is None else f"return {v(s)}")
            case mir.Unreachable():
                w.stmt("abort()")

    def store_value(self, w: CWriter, dst: str, src: int) -> None:
        layout = self.fn.locals[src].layout
        if layout.prim is not None:
            w.stmt(f"vl_put_{MEMORY[layout.prim]}({dst}, {self.value(src)})")
        elif layout.size:
            w.stmt(f"vl_copy({dst}, {self.address(src)}, {layout.size})")


#
# Primitive values and arithmetic
#


def constant(value: int | float, scalar: mir.ValType | None) -> str:
    if scalar in ("f32", "f64"):
        n = float(value)
        if math.isinf(n):
            return "INFINITY" if n > 0 else "-INFINITY"
        if math.isnan(n):
            return "NAN"
        return n.hex() + ("f" if scalar == "f32" else "")
    width = 32 if scalar == "i32" else 64
    return f"UINT{width}_C({int(value) % (1 << width)})"


def binary(
    op: vocab.BinaryOperator, ty: vocab.PrimitiveType, a: str, b: str, arch: vocab.Arch
) -> str:
    if ty in vocab.FLOATS:
        return f"{a} {op} {b}"
    width = int_width(ty, arch)
    signed = ty in vocab.SIGNED
    if op in ("/", "%"):
        expr = f"vl_div({a}, {b}, {width}, {int(signed)}, {int(op == '%')})"
    elif op in ("<<", ">>"):
        count = f"({b} & {width - 1}u)"
        expr = (
            f"vl_sar({a}, {count}, {width})"
            if op == ">>" and signed
            else f"{a} {op} {count}"
        )
    elif op in (">", ">=", "<", "<=") and signed:
        signed_type = "vl_i64" if width == 64 else "vl_i32"
        expr = f"{signed_type}({a}) {op} {signed_type}({b})"
    else:
        expr = f"{a} {op} {b}"
    return expr if op in ("==", "!=", "<", "<=", ">", ">=") else narrow(expr, ty)


def convert(
    src: vocab.PrimitiveType, dst: vocab.PrimitiveType, value: str, arch: vocab.Arch
) -> str:
    if src in vocab.FLOATS and dst not in vocab.FLOATS:
        expr = (
            f"vl_trunc_sat({value}, {int_width(dst, arch)}, {int(dst in vocab.SIGNED)})"
        )
    else:
        if src in vocab.SIGNED:
            value = f"vl_i{64 if int_width(src, arch) == 64 else 32}({value})"
        vt, _ = mir.prim_layout(dst, arch)
        expr = f"({c_type(vt)}){value}"
    return narrow(expr, dst)


def narrow(expr: str, ty: vocab.PrimitiveType) -> str:
    if ty in ("Int8", "Int16"):
        width = vocab.WIDTHS[ty]
        sign = 1 << (width - 1)
        return f"(((uint32_t)(uint{width}_t)({expr}) ^ {sign}u) - {sign}u)"
    if ty in ("UInt8", "UInt16"):
        return f"(uint{vocab.WIDTHS[ty]}_t)({expr})"
    return expr


def wrap_extern_result(expr: str, prim: vocab.PrimitiveType | None) -> str:
    if prim == "Bool":
        return f"(uint32_t)(({expr}) != 0)"
    if prim is not None:
        return narrow(expr, prim)
    return expr


def int_width(ty: vocab.PrimitiveType, arch: vocab.Arch) -> int:
    if ty == "USize":
        return vocab.ptr_bits(arch)
    return vocab.WIDTHS.get(ty, 64 if ty in ("Int64", "UInt64") else 32)


def primitive(decl: mir.LocalDecl) -> vocab.PrimitiveType:
    assert decl.layout.prim is not None
    return decl.layout.prim


def local_name(decl: mir.LocalDecl) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", decl.name).strip("_")
    return f"v{decl.id}_{stem}" if stem else f"v{decl.id}"


MEMORY: dict[vocab.PrimitiveType, str] = {
    "Bool": "u8",
    "Int8": "u8",
    "UInt8": "u8",
    "Int16": "u16",
    "UInt16": "u16",
    "Int32": "u32",
    "UInt32": "u32",
    "Int64": "u64",
    "UInt64": "u64",
    "USize": "word",
    "Float32": "f32",
    "Float64": "f64",
}


#
# C declarations
#


HOST_TYPES = """#include <stddef.h>
#include <stdint.h>

#ifndef VOLUTE_HOST_REF_DEFINED
#define VOLUTE_HOST_REF_DEFINED
typedef struct {
    void *value;
    void (*release)(void *);
} VoluteHostRef;
#endif
"""


def host_signature(ext: mir.ExternFunc) -> str:
    ref_result = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
    params = ["uintptr_t out"] if ext.returns_aggregate and not ref_result else []
    for i, p in enumerate(ext.params):
        ty = host_scalar(p) if isinstance(p, mir.ExternDirect) else "void *"
        params.append(f"{ty} a{i}")
    result = (
        host_scalar(ext.result)
        if isinstance(ext.result, mir.ExternDirect)
        else "VoluteHostRef"
        if ref_result
        else "void"
    )
    return prototype(result, link_name(ext.link_name), params)


def host_scalar(abi: mir.ExternDirect) -> str:
    return "uintptr_t" if abi.pointer_sized else c_type(abi.valtype)


def drop_result_signature(name: str) -> str:
    return f"void {name}_drop_result({name}_result *result)"


RESERVED_C_SYMBOLS = frozenset(
    {
        "main",
        "volute_main",
        "volute_run",
        "volute_report_leaks",
        "VoluteHostRef",
    }
)


def link_name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name) or name in C_KEYWORDS:
        raise ValueError(f"{name!r} is not a C identifier for an external symbol")
    if (
        name.startswith("vl_")
        or name in RESERVED_C_SYMBOLS
        or name.endswith(("_result", "_drop_result"))
    ):
        raise ValueError(f"{name!r} is reserved by the C backend")
    return name


C_KEYWORDS = frozenset(
    [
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
    ]
)


def c_type(vt: mir.ValType | None) -> str:
    match vt:
        case None:
            return "void"
        case "i32":
            return "uint32_t"
        case "i64":
            return "uint64_t"
        case "f32":
            return "float"
        case "f64":
            return "double"
        case _:
            raise InternalError(f"unexpected C scalar {vt}")
