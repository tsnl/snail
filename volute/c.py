"""Emit C11 and its public C ABI from specialized, ownership-checked MIR."""

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from . import mir, suspend, vocab
from .excepts import InternalError

__all__ = ["Emitter", "FunctionEmitter", "emit", "header"]


#
# Public API
#


def emit(program: mir.Program) -> str:
    return Emitter(program).source()


def header(program: mir.Program) -> str:
    return Emitter(program).header()


#
# Translation unit, public symbols and host ABI
#


@dataclass
class Emitter:
    program: mir.Program
    plans: dict[str, suspend.Plan] = field(init=False)
    names: dict[str, str] = field(default_factory=dict, init=False)
    aggregate_results: set[str] = field(default_factory=set, init=False)
    constants: dict[tuple[bytes, int], str] = field(default_factory=dict, init=False)
    helpers: dict[str, str] = field(default_factory=dict, init=False)
    arc_helpers: dict[tuple[mir.ArcPlan, bool], str] = field(
        default_factory=dict, init=False
    )
    drop_ids: dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.plans = suspend.plan(self.program)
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

    @property
    def has_callbacks(self) -> bool:
        return any(
            e.link_name.startswith(vocab.CALLBACK_PREFIX) for e in self.program.externs
        )

    def header(self) -> str:
        from . import c_frames

        public: dict[str, str] = {}

        def declare(name: str, signature: str) -> None:
            if name in public and public[name] != signature:
                raise ValueError(f"incompatible C declarations for {name}")
            public[name] = signature

        for ext in self.program.externs:
            name = link_name(ext.link_name.removeprefix(vocab.CALLBACK_PREFIX))
            declare(name, host_signature(ext))
            if ext.link_name.startswith(vocab.CALLBACK_PREFIX) and isinstance(
                ext.result, mir.ExternRef | mir.ExternOptionRef
            ):
                declare(name + "_store", ref_store_signature(name))
        for fn in self.program.functions:
            if fn.export is None:
                continue
            name = self.names[fn.name]
            if fn.name in self.plans:
                declarations = [(name + "_start", c_frames.start_signature(self, fn))]
            else:
                declarations = [(name, self.signature(fn))]
            if fn.ret_slot is not None:
                layout = fn.locals[fn.ret_slot].layout
                result = f"{name}_result"
                declarations.append(
                    (
                        result,
                        f"typedef struct {{ _Alignas({layout.align}) unsigned char bytes[{layout.size}]; }} {result}",
                    )
                )
                if layout.arc is not None:
                    declarations.append(
                        (f"{name}_drop_result", drop_result_signature(name))
                    )
            for symbol, declaration in declarations:
                if symbol in public:
                    raise ValueError(f"duplicate C symbol {symbol}")
                public[symbol] = declaration
        out = [HOST_TYPES]
        if self.has_callbacks:
            out.append(c_frames.runtime_header())
        out.extend(f"{s};" for s in public.values())
        if any(
            f.export == "main" and f.name not in self.plans
            for f in self.program.functions
        ):
            out.append("void volute_run(void);")
        out.append("size_t volute_report_leaks(void);")
        body = "\n".join(out)
        guard = "VOLUTE_H_" + sha256(body.encode()).hexdigest()[:16].upper()
        return f"#ifndef {guard}\n#define {guard}\n{body}\n#endif\n"

    def source(self) -> str:
        from . import c_frames

        prelude = [
            self.header(),
            Path(__file__).with_name("c_runtime.h").read_text(),
            f'_Static_assert(sizeof(uintptr_t) == {vocab.ptr_bytes(self.program.arch)}, "wrong target pointer width");',
        ]
        if self.has_callbacks:
            prelude.append(c_frames.runtime_source())
        prototypes: list[str] = []
        bodies = [self.intrinsic(i) for i in self.program.intrinsics]
        bodies.extend(self.extern(e) for e in self.program.externs)
        for fn in self.program.functions:
            if fn.name in self.plans:
                frame = c_frames.FrameEmitter(self, fn, self.plans[fn.name])
                prototypes.append(frame.declarations())
                bodies.append(frame.body())
            else:
                prototypes.append(self.signature(fn) + ";")
                bodies.append(FunctionEmitter(self, fn).body())
                if fn.export == "main":
                    bodies.append(self.runner(fn))
            if fn.export is not None and fn.ret_slot is not None:
                plan = fn.locals[fn.ret_slot].layout.arc
                if plan is not None:
                    drop = self.arc_helper(plan, False)
                    bodies.append(
                        function(
                            drop_result_signature(self.names[fn.name]),
                            [f"{drop}((uintptr_t)result);"],
                        )
                    )
        bodies.append(self.leak_report())
        data: list[str] = []
        for (content, align), name in self.constants.items():
            rows = [
                ", ".join(f"0x{b:02x}" for b in content[i : i + 16])
                for i in range(0, len(content), 16)
            ]
            data.append(
                f"_Alignas({align}) static unsigned char {name}[] = {{\n    "
                + ",\n    ".join(rows or ["0"])
                + "\n};"
            )
        helpers = list(self.helpers.values())
        if any(i.link_name == "call_drop" for i in self.program.intrinsics):
            cases = [
                f"case {i}: {name}(p); return;" for name, i in self.drop_ids.items()
            ]
            helpers.append(
                function(
                    "static void vl_call_drop(uintptr_t p, uint32_t id)",
                    ["switch (id) {", *indent(cases), "default: abort();", "}"],
                )
            )
        return (
            "\n\n".join([*prelude, "\n".join(prototypes), *data, *helpers, *bodies])
            + "\n"
        )

    def signature(self, fn: mir.Function) -> str:
        params: list[str] = []
        if fn.ret_slot is not None:
            params.append(f"uintptr_t {local_name(fn.locals[fn.ret_slot])}")
        for i in fn.param_locals:
            scalar = fn.locals[i].layout.scalar
            ty = c_type(scalar) if scalar is not None else "uintptr_t"
            params.append(f"{ty} {local_name(fn.locals[i])}")
        prefix = "" if fn.export else "static "
        return prototype(prefix + c_type(fn.result_scalar), self.names[fn.name], params)

    def constant(self, content: bytes, align: int) -> str:
        key = (content, align)
        if key not in self.constants:
            self.constants[key] = f"vl_data{len(self.constants)}"
        return f"(uintptr_t){self.constants[key]}"

    def runner(self, fn: mir.Function) -> str:
        if fn.ret_slot is None:
            lines = ["(void)volute_main();"]
        else:
            layout = fn.locals[fn.ret_slot].layout
            lines = [
                "volute_main_result result;",
                "volute_main((uintptr_t)&result);",
            ]
            if layout.arc is not None:
                lines.append("volute_main_drop_result(&result);")
        return function("void volute_run(void)", lines)

    def leak_report(self) -> str:
        types = ", ".join(c_string(n) for n in self.program.type_names) or "NULL"
        return function(
            "size_t volute_report_leaks(void)",
            [
                f"static const char *const types[] = {{ {types} }};",
                "size_t count = 0;",
                "for (VlBlock *b = vl_blocks; b; b = b->next) {",
                f'    const char *name = b->type < {len(self.program.type_names)}u ? types[b->type] : "unknown";',
                '    fprintf(stderr, "leak: %" PRIuPTR " bytes at 0x%" PRIxPTR " (%s)\\n", b->size, b->data, name);',
                "    ++count;",
                "}",
                "return count;",
            ],
        )

    def intrinsic(self, intr: mir.IntrinsicFunc) -> str:
        params = (["uintptr_t out"] if intr.returns_aggregate else []) + [
            f"{c_type(t)} a{i}" for i, t in enumerate(intr.params)
        ]
        sig = prototype("static " + c_type(intr.result), self.names[intr.name], params)
        match intr.link_name:
            case "heap_alloc":
                lines = ["return vl_alloc(a0, a1, a2);"]
            case "heap_free":
                lines = ["vl_free(a0);"]
            case "mem_copy":
                lines = ["vl_copy(a0, a1, a2);"]
            case "mem_fill":
                lines = ["vl_fill(a0, a1, a2);"]
            case "f32_bits" | "f64_bits":
                lines = [
                    f"{c_type(intr.result)} bits;",
                    "memcpy(&bits, &a0, sizeof bits);",
                    "return bits;",
                ]
            case "store2" | "store3":
                lines = [
                    f"vl_put_word(out + {i} * sizeof(uintptr_t), a{i});"
                    for i in range(len(intr.params))
                ]
            case "call_drop":
                lines = ["vl_call_drop(a0, a1);"]
            case "span_drop_fn":
                assert intr.span_drop is not None
                align, stride, plan = intr.span_drop
                drop = self.arc_helper(plan, False)
                name = f"vl_span_drop{len(self.helpers)}"
                prefix = max(vocab.ptr_bytes(self.program.arch), align)
                self.helpers[name] = function(
                    f"static void {name}(uintptr_t p)",
                    [
                        "uintptr_t count = vl_get_word(p);",
                        f"for (uintptr_t i = 0; i < count; ++i) {drop}(p + {prefix} + i * {stride});",
                    ],
                )
                lines = [f"return {self.drop_index(name)};"]
            case _:
                raise ValueError(
                    f"C does not implement intrinsic {intr.link_name}; select backend = c before lowering"
                )
        return function(sig, lines)

    def extern(self, ext: mir.ExternFunc) -> str:
        callback = ext.link_name.startswith(vocab.CALLBACK_PREFIX)
        params: list[str] = []
        args: list[str] = []
        ref_result = isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef)
        if callback:
            params.append("VoluteTicket *ticket")
            args.append("ticket")
        elif ext.returns_aggregate:
            params.append("uintptr_t out")
            if not ref_result:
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
        name = link_name(ext.link_name.removeprefix(vocab.CALLBACK_PREFIX))
        raw = f"{name}({', '.join(args)})"
        if callback:
            if isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef):
                store = function(
                    ref_store_signature(name),
                    [
                        "uintptr_t out = (uintptr_t)destination;",
                        *self.box_ref(ext.result),
                    ],
                )
                if self.helpers.setdefault(name + "_store", store) != store:
                    raise ValueError(f"incompatible callback result types for {name}")
            return function(
                prototype("static void", self.names[ext.name], params), [raw + ";"]
            )
        result = (
            c_type(ext.result.valtype)
            if isinstance(ext.result, mir.ExternDirect)
            else "void"
        )
        sig = prototype("static " + result, self.names[ext.name], params)
        if isinstance(ext.result, mir.ExternRef | mir.ExternOptionRef):
            lines = [f"VoluteHostRef r = {raw};", *self.box_ref(ext.result)]
        else:
            lines = [f"{'return ' if result != 'void' else ''}{raw};"]
        return function(sig, lines)

    def box_ref(self, result: mir.ExternRef | mir.ExternOptionRef) -> list[str]:
        self.helpers["vl_release_host"] = function(
            "static void vl_release_host(uintptr_t p)",
            [
                "VoluteHostRef r = vl_get_ref(p);",
                "if (r.release) r.release(r.value);",
            ],
        )
        lines: list[str] = []
        offset = 0
        if isinstance(result, mir.ExternOptionRef):
            offset = result.val_offset
            lines.extend(["vl_put_u32(out, r.value != NULL);", "if (!r.value) return;"])
        else:
            lines.append("if (!r.value) abort();")
        alloc = self.names["prelude.arc.Arc.alloc"]
        index = self.drop_index("vl_release_host")
        lines.extend(
            [
                f"uintptr_t ctrl = {alloc}(sizeof r, _Alignof(VoluteHostRef), {index}, {result.type_id});",
                f"vl_put_ref(ctrl + {mir.ARC_HEADER_SIZE}, r);",
                f"vl_put_word(out + {offset}, ctrl);",
            ]
        )
        return lines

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
        match plan:
            case mir.ArcWord(offset=off, weak=weak):
                operation = "retain" if retain else "release"
                kind = "weak" if weak else "strong"
                action = self.names[f"prelude.arc.Arc.{operation}_{kind}"]
                lines = [f"{action}(vl_get_word(p + {off}));"]
            case mir.ArcFields(fields=fields):
                lines = [
                    f"{self.arc_helper(child, retain)}(p + {off});"
                    for off, child in fields
                ]
            case mir.ArcArray(length=n, stride=stride, element=child):
                op = self.arc_helper(child, retain)
                lines = [f"for (uintptr_t i = 0; i < {n}; ++i) {op}(p + i * {stride});"]
            case mir.ArcCases(cases=cases):
                arms = [
                    f"case {tag}: {self.arc_helper(child, retain)}(p); break;"
                    for tag, child in cases
                ]
                lines = ["switch (vl_get_u32(p)) {", *indent(arms), "}"]
        self.helpers[name] = function(f"static void {name}(uintptr_t p)", lines)
        return name


#
# Function locals and MIR statements
#


@dataclass
class FunctionEmitter:
    module: Emitter
    fn: mir.Function

    def body(self) -> str:
        params = {*self.fn.param_locals, self.fn.ret_slot}
        declarations = [
            self.declaration(d) + ";" for d in self.fn.locals if d.id not in params
        ]
        return function(
            self.module.signature(self.fn),
            [*declarations, *self.statements(self.fn.body)],
        )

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
        if decl.storage == "slot":
            base = f"(uintptr_t){base}"
        if decl.storage == "arc":
            offset += max(mir.ARC_HEADER_SIZE, decl.layout.align)
        return f"({base} + {offset})" if offset else base

    def statements(self, stmts: Iterable[mir.Stmt]) -> Iterator[str]:
        for stmt in stmts:
            yield from self.statement(stmt)

    def statement(self, stmt: mir.Stmt) -> Iterator[str]:
        v, addr = self.value, self.address
        loc = self.fn.locals
        mod = self.module
        match stmt:
            case mir.ConstScalar(d, val):
                yield f"{v(d)} = {constant(val, loc[d].layout.scalar)};"
            case mir.ConstAddr(d, data, align):
                yield f"{v(d)} = {mod.constant(data, align)};"
            case mir.InitBytes(d, data, align):
                if any(data):
                    yield f"vl_copy({addr(d)}, {mod.constant(data, align)}, {len(data)});"
                else:
                    yield f"vl_fill({addr(d)}, 0, {len(data)});"
            case mir.CopyScalar(d, s):
                yield f"{v(d)} = {v(s)};"
            case mir.Unary(d, op, s):
                yield f"{v(d)} = {narrow(f'{op}{v(s)}', primitive(loc[d]))};"
            case mir.Binary(d, op, a, b):
                expr = binary(op, primitive(loc[a]), v(a), v(b), mod.program.arch)
                yield f"{v(d)} = {expr};"
            case mir.Convert(d, s):
                expr = convert(
                    primitive(loc[s]), primitive(loc[d]), v(s), mod.program.arch
                )
                yield f"{v(d)} = {expr};"
            case mir.OffsetAddr(d, s, off):
                yield f"{v(d)} = {addr(s, off)};"
            case mir.IndexAddr(d, base, i, stride):
                yield f"{v(d)} = {addr(base)} + (uintptr_t){v(i)} * {stride};"
            case mir.BoundsCheck(i, limit, literal):
                yield f"if ({v(i)} >= {limit if literal else v(limit)}) abort();"
            case mir.LoadScalar(d, s, off):
                ty = primitive(loc[d])
                yield f"{v(d)} = {narrow(f'vl_get_{MEMORY[ty]}({addr(s, off)})', ty)};"
            case mir.StoreScalar(d, s, off):
                yield f"vl_put_{MEMORY[primitive(loc[s])]}({addr(d, off)}, {v(s)});"
            case mir.CloneMem(d, s):
                layout = loc[d].layout
                yield f"vl_copy({addr(d)}, {addr(s)}, {layout.size});"
                if layout.arc is not None:
                    yield f"{mod.arc_helper(layout.arc, True)}({addr(d)});"
            case mir.OverwriteMem(d, s):
                layout = loc[s].layout
                if layout.arc is not None:
                    yield f"{mod.arc_helper(layout.arc, False)}({addr(d)});"
                yield f"vl_copy({addr(d)}, {addr(s)}, {layout.size});"
            case mir.BoxArc(d, s, type_id):
                layout = loc[d].layout
                index = (
                    0
                    if layout.arc is None
                    else mod.drop_index(mod.arc_helper(layout.arc, False))
                )
                alloc = mod.names["prelude.arc.Arc.alloc"]
                yield f"{v(d)} = {alloc}({layout.size}, {layout.align}, {index}, {type_id});"
                if s is not None:
                    yield from self.store_value(addr(d), s)
            case mir.RetainCtrl(d, s):
                yield f"{v(d)} = {v(s)};"
                yield f"{mod.names['prelude.arc.Arc.retain_strong']}({v(d)});"
            case mir.ExtractCtrl(d, s, off, data):
                if data is not None:
                    yield f"{v(data)} = vl_get_word({addr(s)});"
                yield f"{v(d)} = vl_get_word({addr(s, off)});"
            case mir.MakeFatPtr(d, data, ctrl, length):
                words = [data, ctrl] if length is None else [data, length, ctrl]
                for i, word in enumerate(words):
                    yield f"vl_put_word({addr(d, i * vocab.ptr_bytes(mod.program.arch))}, {v(word) if word is not None else '0'});"
            case mir.Assemble(d, tag, fields):
                if tag is not None:
                    yield f"vl_put_u32({addr(d)}, {tag});"
                for off, s in fields:
                    yield from self.store_value(addr(d, off), s)
            case mir.Drop(s):
                if loc[s].storage == "arc":
                    yield f"{mod.names['prelude.arc.Arc.release_strong']}({v(s)});"
                else:
                    plan = loc[s].layout.arc
                    assert plan is not None
                    yield f"{mod.arc_helper(plan, False)}({addr(s)});"
            case mir.Call(d, callee, args):
                values = [addr(a) if loc[a].storage == "slot" else v(a) for a in args]
                prefix = ""
                if callee in mod.aggregate_results:
                    assert d is not None
                    values.insert(0, addr(d))
                elif d is not None:
                    prefix = f"{v(d)} = "
                yield f"{prefix}{mod.names[callee]}({', '.join(values)});"
            case mir.If(cond, yes, no):
                yield f"if ({v(cond)}) {{"
                yield from indent(self.statements(yes))
                if no:
                    yield "} else {"
                    yield from indent(self.statements(no))
                yield "}"
            case mir.Loop(label, body):
                yield "for (;;) {"
                yield f"vl_continue{label}: ;"
                yield from indent(self.statements(body))
                yield "}"
                yield f"vl_break{label}: ;"
            case mir.Break(label):
                yield f"goto vl_break{label};"
            case mir.Continue(label):
                yield f"goto vl_continue{label};"
            case mir.Return(s):
                yield "return;" if s is None else f"return {v(s)};"
            case mir.Unreachable():
                yield "abort();"

    def store_value(self, dst: str, src: int) -> Iterator[str]:
        layout = self.fn.locals[src].layout
        if layout.prim is not None:
            yield f"vl_put_{MEMORY[layout.prim]}({dst}, {self.value(src)});"
        elif layout.size:
            yield f"vl_copy({dst}, {self.address(src)}, {layout.size});"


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
    callback = ext.link_name.startswith(vocab.CALLBACK_PREFIX)
    params: list[str] = []
    if callback:
        params.append("VoluteTicket *ticket")
    elif ext.returns_aggregate and not ref_result:
        params.append("uintptr_t out")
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
    name = link_name(ext.link_name.removeprefix(vocab.CALLBACK_PREFIX))
    return prototype("void" if callback else result, name, params)


def host_scalar(abi: mir.ExternDirect) -> str:
    return "uintptr_t" if abi.pointer_sized else c_type(abi.valtype)


def drop_result_signature(name: str) -> str:
    return f"void {name}_drop_result({name}_result *result)"


def ref_store_signature(name: str) -> str:
    return f"void {name}_store(void *destination, VoluteHostRef r)"


def link_name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name) or name in C_KEYWORDS:
        raise ValueError(f"{name!r} is not a C identifier for an external symbol")
    if name.startswith("vl_") or name in {"volute_run", "volute_report_leaks"}:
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


def c_string(value: str) -> str:
    return (
        '"'
        + "".join(
            chr(b) if 32 <= b < 127 and b not in (34, 63, 92) else f"\\{b:03o}"
            for b in value.encode()
        )
        + '"'
    )


def prototype(result: str, name: str, params: Iterable[str]) -> str:
    return f"{result} {name}({', '.join(params) or 'void'})"


def function(signature: str, lines: Iterable[str]) -> str:
    return "\n".join([signature + " {", *indent(lines), "}"])


def indent(lines: Iterable[str]) -> Iterator[str]:
    return ("    " + line for line in lines)
