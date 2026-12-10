"""Lower a checked `tir.Program` directly into a WasmGC `.wasm` binary.

Monomorphization, zero-size erasure, layout generation, and binary encoding all
happen in one pass per reachable specialization—no intermediate LIR tree, no
WAT text, and no external assembler.
"""

import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import tir, vocab
from .excepts import TypeCheckError

__all__ = ["emit"]


#
# Public API
#


def emit(program: tir.Program) -> bytes:
    """Specialize everything reachable from `program.entry` and encode WasmGC bytes."""
    compiler = Compiler(program)
    return compiler.compile()


#
# Wasm value types and layouts
#


type ValType = Literal["i32", "i64", "f32", "f64"]


@dataclass(frozen=True)
class Scalar:
    valtype: ValType


@dataclass(frozen=True)
class Ref:
    layout: int


@dataclass(frozen=True)
class Func:
    signature: int


type WasmType = Scalar | Ref | Func


@dataclass(frozen=True)
class StructLayout:
    name: str
    fields: tuple[WasmType, ...]
    parent: int | None = None
    open: bool = False


@dataclass(frozen=True)
class ArrayLayout:
    name: str
    element: WasmType
    packed: bool = False


@dataclass(frozen=True)
class SigLayout:
    name: str
    params: tuple[WasmType, ...]
    result: WasmType | None


type Layout = StructLayout | ArrayLayout | SigLayout


@dataclass(frozen=True)
class CompiledFunc:
    name: str
    params: tuple[WasmType, ...]
    result: WasmType | None
    extra_locals: tuple[WasmType, ...] = ()
    parts: tuple[bytes | str, ...] = ()
    link_name: str | None = None
    export: str | None = None
    signature: int | None = None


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
# Program compiler (`tir.Program -> bytes`)
#


@dataclass
class Compiler:
    program: tir.Program
    layouts: list[Layout] = field(default_factory=list)
    layout_index: dict[str, int] = field(default_factory=dict)
    sizes: dict[tir.Type, bool] = field(default_factory=dict)
    data: list[bytes] = field(default_factory=list)
    data_index: dict[bytes, int] = field(default_factory=dict)
    imports: list[CompiledFunc] = field(default_factory=list)
    defined: list[CompiledFunc] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    ref_funcs: dict[str, None] = field(default_factory=dict)
    pending: list[Spec] = field(default_factory=list)

    def compile(self) -> bytes:
        main = self.program.entry
        assert isinstance(main.owner, tir.ImplDecl)
        root = Spec(main, main.owner, main.self_type, (), ())
        self.pending.append(root)
        while self.pending:
            spec = self.pending.pop()
            if spec.name not in self.started:
                self._specialize(spec, export="main" if spec == root else None)
        self._emit_byte_accessors()
        return self._encode_module()

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def _specialize(self, spec: Spec, export: str | None = None) -> None:
        if len(self.started) == SPECIALIZATION_LIMIT:
            raise TypeCheckError(
                spec.method.loc,
                "specialization-limit",
                f"more than {SPECIALIZATION_LIMIT} specializations;"
                " does a generic method call itself at a growing type?",
            )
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
        params: list[WasmType] = []
        locals_map: dict[int, int | None] = {}
        next_param_id = 0
        if method.has_self:
            self_ty = self.ir_type(spec.receiver)
            if self_ty is not None:
                locals_map[0] = len(params)
                params.append(self_ty)
            else:
                locals_map[0] = None
            next_param_id = 1
        for offset, (_, p_type) in enumerate(method.params):
            ty = self.ir_type(tir.substitute(p_type, env))
            if ty is not None:
                locals_map[next_param_id + offset] = len(params)
                params.append(ty)
            else:
                locals_map[next_param_id + offset] = None
        result = self.ir_type(tir.substitute(method.result, env))
        if method.body is None:
            self.imports.append(
                CompiledFunc(
                    spec.name, tuple(params), result, link_name=method.link_name
                )
            )
            return
        emitter = FnEmitter(
            compiler=self,
            fn_name=spec.name,
            env=env,
            param_count=len(params),
            locals_map=locals_map,
        )
        emitter.emit(method.body)
        emitter.code.append(0x0B)
        self.defined.append(
            CompiledFunc(
                spec.name,
                tuple(params),
                result,
                tuple(emitter.extra_locals),
                emitter.finish(),
                export=export,
            )
        )

    def resolve_trait_impl(
        self, trait: tir.TraitDecl, receiver: tir.Type
    ) -> tuple[tir.ImplDecl, tuple[tir.Type, ...]]:
        for impl in self.program.impls:
            if impl.trait is not trait:
                continue
            bindings = tir.match_impl(impl, receiver, self._implements_concrete)
            if bindings is not None:
                return impl, bindings
        raise AssertionError(
            f"missing impl of {trait.qualified} for {tir.describe(receiver)}"
        )

    def _implements_concrete(self, ty: tir.Type, trait: tir.TraitDecl) -> bool:
        if trait.qualified == "prelude.Any":
            return True
        return any(
            tir.match_impl(impl, ty, self._implements_concrete) is not None
            for impl in self.program.impls
            if impl.trait is trait
        )

    #
    # Representations, layouts, constants, runtime bridge
    #

    def zero_size(self, type_: tir.Type) -> bool:
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                return True
            case tir.ArrayType(element=element, length=length):
                return length == 0 or self.zero_size(element)
            case tir.StructType() | tir.RecordType():
                if type_ not in self.sizes:
                    self.sizes[type_] = False
                    self.sizes[type_] = all(
                        self.zero_size(f.type) for f in tir.fields_of(type_)
                    )
                return self.sizes[type_]
            case _:
                return False

    def ir_type(self, type_: tir.Type) -> WasmType | None:
        if self.zero_size(type_):
            return None
        match type_:
            case tir.PrimitiveType(name="Text"):
                return self.ir_type(tir.BYTES)
            case tir.PrimitiveType(name=name):
                return Scalar(VALTYPES[name])
            case _:
                return Ref(self.layout_of(type_))

    def stored(self, types: tuple[tir.Type, ...]) -> tuple[WasmType, ...]:
        return tuple(ir for ty in types if (ir := self.ir_type(ty)) is not None)

    def slot(self, types: tuple[tir.Type, ...], first: int, index: int) -> int:
        return first + sum(not self.zero_size(ty) for ty in types[:index])

    def reserve_layout(self, name: str) -> int:
        idx = len(self.layouts)
        self.layout_index[name] = idx
        self.layouts.append(StructLayout(name, ()))
        return idx

    def layout_of(self, type_: tir.Type) -> int:
        if isinstance(type_, tir.ArrayType):
            return self.storage(type_.element)
        name = tir.describe(type_, qualified=True)
        if name in self.layout_index:
            return self.layout_index[name]
        idx = self.reserve_layout(name)
        match type_:
            case tir.SpanType(element=element):
                self.layouts[idx] = StructLayout(
                    name, (Ref(self.storage(element)), I32, I32)
                )
            case tir.RecordType() | tir.StructType():
                fields = tuple(f.type for f in tir.fields_of(type_))
                self.layouts[idx] = StructLayout(name, self.stored(fields))
            case tir.EnumType():
                self.layouts[idx] = StructLayout(name, (I32,), open=True)
                for case_name, _, payload in tir.cases_of(type_):
                    c_name = f"{name}.{case_name}"
                    c_idx = self.reserve_layout(c_name)
                    fields = (I32, *self.stored(tuple(f.type for f in payload)))
                    self.layouts[c_idx] = StructLayout(c_name, fields, parent=idx)
            case tir.FnType(params=params, result=result):
                code_idx = self.reserve_layout(name + ".code")
                self.layouts[idx] = StructLayout(name, (Func(code_idx),), open=True)
                self.layouts[code_idx] = SigLayout(
                    name + ".code",
                    (Ref(idx), *self.stored(params)),
                    self.ir_type(result),
                )
            case _:
                raise AssertionError(f"cannot lay out {type_}")
        return idx

    def storage(self, element: tir.Type) -> int:
        name = f"array {tir.describe(element, qualified=True)}"
        if name in self.layout_index:
            return self.layout_index[name]
        idx = self.reserve_layout(name)
        stored = self.ir_type(element)
        packed = element == tir.UINT8 or stored is None
        self.layouts[idx] = ArrayLayout(name, I32 if stored is None else stored, packed)
        return idx

    def constant(self, content: bytes) -> int:
        if content not in self.data_index:
            self.data_index[content] = len(self.data)
            self.data.append(content)
        return self.data_index[content]

    def _emit_byte_accessors(self) -> None:
        span_name = tir.describe(tir.BYTES, qualified=True)
        if span_name not in self.layout_index:
            return
        span = self.layout_index[span_name]
        storage = self.storage(tir.UINT8)
        span_ref = Ref(span)

        # snail_bytes_length(bytes) -> i32
        code = bytearray()
        code.extend(b"\x20\x00\xfb\x02" + uleb(span) + uleb(SPAN_LENGTH) + b"\x0b")
        self.defined.append(
            CompiledFunc(
                "snail_bytes_length",
                (span_ref,),
                I32,
                parts=(bytes(code),),
                export="snail_bytes_length",
            )
        )

        # snail_bytes_get(bytes, index) -> i32
        code = bytearray()
        code.extend(b"\x20\x00\xfb\x02" + uleb(span) + uleb(SPAN_ARRAY))
        code.extend(b"\x20\x00\xfb\x02" + uleb(span) + uleb(SPAN_OFFSET))
        code.extend(b"\x20\x01\x6a")
        code.extend(b"\xfb\x0d" + uleb(storage) + b"\x0b")
        self.defined.append(
            CompiledFunc(
                "snail_bytes_get",
                (span_ref, I32),
                I32,
                parts=(bytes(code),),
                export="snail_bytes_get",
            )
        )

        # snail_bytes_new(length) -> span
        code = bytearray()
        code.extend(b"\x20\x00\xfb\x07" + uleb(storage))
        code.extend(b"\x41\x00\x20\x00")
        code.extend(b"\xfb\x00" + uleb(span) + b"\x0b")
        self.defined.append(
            CompiledFunc(
                "snail_bytes_new",
                (I32,),
                span_ref,
                parts=(bytes(code),),
                export="snail_bytes_new",
            )
        )

        # snail_bytes_set(bytes, index, byte)
        code = bytearray()
        code.extend(b"\x20\x00\xfb\x02" + uleb(span) + uleb(SPAN_ARRAY))
        code.extend(b"\x20\x00\xfb\x02" + uleb(span) + uleb(SPAN_OFFSET))
        code.extend(b"\x20\x01\x6a\x20\x02")
        code.extend(b"\xfb\x0e" + uleb(storage) + b"\x0b")
        self.defined.append(
            CompiledFunc(
                "snail_bytes_set",
                (span_ref, I32, I32),
                None,
                parts=(bytes(code),),
                export="snail_bytes_set",
            )
        )

    #
    # Binary module assembly
    #

    def _encode_module(self) -> bytes:
        all_funcs = (*self.imports, *self.defined)
        func_index = {f.name: i for i, f in enumerate(all_funcs)}
        extra_sigs: list[tuple[tuple[WasmType, ...], WasmType | None]] = []
        sig_index: dict[tuple[tuple[WasmType, ...], WasmType | None], int] = {}
        func_type_index: dict[str, int] = {}
        for fn in all_funcs:
            if fn.signature is not None:
                func_type_index[fn.name] = fn.signature
            else:
                key = (fn.params, fn.result)
                if key not in sig_index:
                    sig_index[key] = len(self.layouts) + len(extra_sigs)
                    extra_sigs.append(key)
                func_type_index[fn.name] = sig_index[key]

        out = bytearray(b"\x00asm\x01\x00\x00\x00")
        # Section 1: Types
        type_entries: list[bytes] = []
        if self.layouts:
            type_entries.append(
                b"\x4e" + vec([encode_layout(lay) for lay in self.layouts])
            )
        for params, res in extra_sigs:
            type_entries.append(encode_func_type(params, res))
        if type_entries:
            out.extend(section(1, vec(type_entries)))
        # Section 2: Imports
        if self.imports:
            out.extend(
                section(
                    2,
                    vec(
                        [
                            encode_name("snail_runtime")
                            + encode_name(f.link_name or "")
                            + b"\x00"
                            + uleb(func_type_index[f.name])
                            for f in self.imports
                        ]
                    ),
                )
            )
        # Section 3: Functions
        if self.defined:
            out.extend(
                section(3, vec([uleb(func_type_index[f.name]) for f in self.defined]))
            )
        # Section 7: Exports
        exports = [
            encode_name(f.export) + b"\x00" + uleb(func_index[f.name])
            for f in all_funcs
            if f.export is not None
        ]
        if exports:
            out.extend(section(7, vec(exports)))
        # Section 9: Declarative elements for ref.func
        if self.ref_funcs:
            seg = b"\x03\x00" + vec([uleb(func_index[n]) for n in self.ref_funcs])
            out.extend(section(9, vec([seg])))
        # Section 12: Data count (must precede Code section 10)
        if self.data:
            out.extend(section(12, uleb(len(self.data))))
        # Section 10: Code
        if self.defined:
            bodies: list[bytes] = []
            for fn in self.defined:
                raw_code = b"".join(
                    uleb(func_index[p]) if isinstance(p, str) else p for p in fn.parts
                )
                payload = encode_locals(fn.extra_locals) + raw_code
                bodies.append(uleb(len(payload)) + payload)
            out.extend(section(10, vec(bodies)))
        # Section 11: Data
        if self.data:
            out.extend(
                section(11, vec([b"\x01" + uleb(len(d)) + d for d in self.data]))
            )
        # Section 0: Name custom section
        sub = bytearray()
        if all_funcs:
            fn_map = vec(
                [uleb(i) + encode_name(f.name) for i, f in enumerate(all_funcs)]
            )
            sub.extend(b"\x01" + uleb(len(fn_map)) + fn_map)
        if self.layouts:
            ty_map = vec(
                [uleb(i) + encode_name(lay.name) for i, lay in enumerate(self.layouts)]
            )
            sub.extend(b"\x04" + uleb(len(ty_map)) + ty_map)
        if sub:
            out.extend(section(0, encode_name("name") + bytes(sub)))
        return bytes(out)


#
# Function-body emitter (`tir.Expr -> Wasm bytecode`)
#


@dataclass
class FnEmitter:
    compiler: Compiler
    fn_name: str
    env: Mapping[tir.ParamType, tir.Type]
    param_count: int
    locals_map: dict[int, int | None]
    capture_env_local: int | None = None
    capture_layout: int | None = None
    capture_types: tuple[tir.Type, ...] = ()
    extra_locals: list[WasmType] = field(default_factory=list)
    code: bytearray = field(default_factory=bytearray)
    parts: list[bytes | str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    closures_made: int = 0

    def sub(self, type_: tir.Type) -> tir.Type:
        return tir.substitute(type_, self.env)

    def alloc_local(self, ty: WasmType) -> int:
        idx = self.param_count + len(self.extra_locals)
        self.extra_locals.append(ty)
        return idx

    def emit_func_idx(self, name: str) -> None:
        if self.code:
            self.parts.append(bytes(self.code))
            self.code.clear()
        self.parts.append(name)

    def finish(self) -> tuple[bytes | str, ...]:
        if self.code:
            self.parts.append(bytes(self.code))
            self.code.clear()
        return tuple(self.parts)

    def emit_drop(self, node: tir.Expr) -> None:
        if self.emit(node) is not None:
            self.code.append(0x1A)

    def emit(self, node: tir.Expr) -> WasmType | None:
        match node:
            case tir.Unit():
                return None
            case tir.Const(value=value, type=ty):
                if isinstance(value, bytes):
                    return self._emit_text(value)
                v = VALTYPES[ty.name]
                self._const(v, int(value) if isinstance(value, bool) else value)
                return Scalar(v)
            case tir.Local(id=local_id):
                idx = self.locals_map[local_id]
                if idx is None:
                    return None
                self._local_get(idx)
                return self.compiler.ir_type(self.sub(node.type))
            case tir.Capture(index=index):
                if self.compiler.zero_size(self.capture_types[index]):
                    return None
                assert (
                    self.capture_env_local is not None
                    and self.capture_layout is not None
                )
                self._local_get(self.capture_env_local)
                slot = self.compiler.slot(self.capture_types, 1, index)
                self._struct_get(self.capture_layout, slot)
                return self.compiler.ir_type(self.capture_types[index])
            case tir.Var(local=local, init=init, rest=rest):
                init_ty = self.emit(init)
                if init_ty is None:
                    self.locals_map[local.id] = None
                else:
                    idx = self.alloc_local(init_ty)
                    self.locals_map[local.id] = idx
                    self._local_set(idx)
                return self.emit(rest)
            case tir.Seq(first=first, rest=rest):
                self.emit_drop(first)
                return self.emit(rest)
            case tir.If(condition=cond, then=then, otherwise=otherwise, type=ty):
                res_ty = self.compiler.ir_type(self.sub(ty))
                self.emit(cond)
                self.code.append(0x04)
                self.code.extend(encode_blocktype(res_ty))
                self.labels.append("")
                self.emit(then)
                self.code.append(0x05)
                self.emit(otherwise)
                self.labels.pop()
                self.code.append(0x0B)
                return res_ty
            case tir.Loop(label=label, body=body):
                self.code.extend(b"\x02\x40")
                self.labels.append(f"{label}.break")
                self.code.extend(b"\x03\x40")
                self.labels.append(f"{label}.continue")
                self.emit(body)
                self.code.extend(b"\x0c\x00")
                self.labels.pop()
                self.code.append(0x0B)
                self.labels.pop()
                self.code.append(0x0B)
                return None
            case tir.Jump(label=label, kind=kind):
                self._br(f"{label}.{kind}")
                return None
            case tir.Unreachable(type=ty):
                self.code.append(0x00)
                return self.compiler.ir_type(self.sub(ty))
            case tir.Set(target=target, value=value):
                match target:
                    case tir.Local(id=local_id):
                        idx = self.locals_map[local_id]
                        self.emit(value)
                        if idx is not None:
                            self._local_set(idx)
                        return None
                    case tir.FieldExpr(receiver=receiver, index=index):
                        recv_ty = self.sub(receiver.type)
                        fields = tuple(f.type for f in tir.fields_of(recv_ty))
                        if self.compiler.zero_size(fields[index]):
                            self.emit_drop(receiver)
                            self.emit_drop(value)
                            return None
                        self.emit(receiver)
                        self.emit(value)
                        layout = self.compiler.layout_of(recv_ty)
                        slot = self.compiler.slot(fields, 0, index)
                        self.code.extend(b"\xfb\x05" + uleb(layout) + uleb(slot))
                        return None
                    case tir.Index(receiver=receiver, index=index):
                        return self._access_element(receiver, index, value)
            case tir.FieldExpr(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                fields = tuple(f.type for f in tir.fields_of(recv_ty))
                field_ty = self.compiler.ir_type(fields[index])
                if field_ty is None:
                    self.emit_drop(receiver)
                    return None
                self.emit(receiver)
                layout = self.compiler.layout_of(recv_ty)
                self._struct_get(layout, self.compiler.slot(fields, 0, index))
                return field_ty
            case tir.Tag(subject=subject):
                subj_ty = self.sub(subject.type)
                assert isinstance(subj_ty, tir.EnumType)
                self.emit(subject)
                self._struct_get(self.compiler.layout_of(subj_ty), 0)
                return I32
            case tir.CaseField(subject=subject, tag=tag, index=index):
                subj_ty = self.sub(subject.type)
                assert isinstance(subj_ty, tir.EnumType)
                enum = self.compiler.layout_of(subj_ty)
                case_name, _, declared = next(
                    (n, t, fs) for n, t, fs in tir.cases_of(subj_ty) if t == tag
                )
                field_types = tuple(f.type for f in declared)
                field_ty = self.compiler.ir_type(field_types[index])
                if field_ty is None:
                    self.emit_drop(subject)
                    return None
                case_layout = self.compiler.layout_index[
                    f"{self.compiler.layouts[enum].name}.{case_name}"
                ]
                self.emit(subject)
                self.code.extend(b"\xfb\x17" + sleb(case_layout))
                self._struct_get(case_layout, self.compiler.slot(field_types, 1, index))
                return field_ty
            case tir.Index(receiver=receiver, index=index):
                return self._access_element(receiver, index, None)
            case tir.Unary(op=op, operand=operand, type=ty):
                assert isinstance(operand.type, tir.PrimitiveType)
                self._unary(op, operand.type.name, operand)
                return Scalar(VALTYPES[ty.name])
            case tir.Binary(op=op, left=left, right=right, type=ty):
                assert isinstance(left.type, tir.PrimitiveType)
                prim = left.type.name
                self._binary(op, prim, left, right)
                if op == "/" and prim in ("Int8", "Int16"):
                    held = self.alloc_local(I32)
                    self._local_set(held)
                    self._local_get(held)
                    self._const("i32", 1 << (vocab.WIDTHS[prim] - 1))
                    self.code.extend(b"\x46\x04\x7f\x00\x05")
                    self._local_get(held)
                    self.code.append(0x0B)
                return Scalar(VALTYPES[ty.name])
            case tir.Convert(value=value, type=target):
                assert isinstance(value.type, tir.PrimitiveType)
                self._convert(value.type.name, target.name, value)
                return Scalar(VALTYPES[target.name])
            case tir.Fmt(pieces=pieces, arguments=arguments):
                return self._join(pieces, arguments)
            case tir.Array(elements=elements, type=ty):
                concrete = self.sub(ty)
                assert isinstance(concrete, tir.ArrayType)
                if self.compiler.zero_size(concrete):
                    for e in elements:
                        self.emit_drop(e)
                    return None
                storage = self.compiler.storage(concrete.element)
                for e in elements:
                    self.emit(e)
                self.code.extend(b"\xfb\x08" + uleb(storage) + uleb(len(elements)))
                return Ref(storage)
            case tir.Build(fields=fields, tag=tag, type=ty):
                return self._build(fields, tag, self.sub(ty))
            case tir.Closure():
                return self._closure(node)
            case tir.CallClosure(callee=callee, arguments=arguments, type=ty):
                return self._call_closure(callee, arguments, self.sub(ty))
            case tir.Call():
                return self._call(node)
            case tir.TraitCall():
                return self._trait_call(node)
            case tir.ViewCall():
                return self._view(node)

    #
    # Aggregates, arrays, spans, strings, closures, calls
    #

    def _emit_text(self, content: bytes) -> WasmType:
        storage = self.compiler.storage(tir.UINT8)
        span = self.compiler.layout_of(tir.BYTES)
        data_idx = self.compiler.constant(content)
        self._const("i32", 0)
        self._const("i32", len(content))
        self.code.extend(b"\xfb\x09" + uleb(storage) + uleb(data_idx))
        self._const("i32", 0)
        self._const("i32", len(content))
        self.code.extend(b"\xfb\x00" + uleb(span))
        return Ref(span)

    def _build(
        self,
        fields: tuple[tuple[int, tir.Expr], ...],
        tag: int | None,
        concrete: tir.Type,
    ) -> WasmType | None:
        if self.compiler.zero_size(concrete):
            for _, e in fields:
                self.emit_drop(e)
            return None
        if isinstance(concrete, tir.EnumType):
            assert tag is not None
            enum = self.compiler.layout_of(concrete)
            case_name = next(n for n, t, _ in tir.cases_of(concrete) if t == tag)
            layout = self.compiler.layout_index[
                f"{self.compiler.layouts[enum].name}.{case_name}"
            ]
            result_ref = Ref(enum)
        else:
            layout = self.compiler.layout_of(concrete)
            result_ref = Ref(layout)
        indices = tuple(i for i, _ in fields)
        if indices == tuple(range(len(fields))):
            if tag is not None:
                self._const("i32", tag)
            for _, e in fields:
                self.emit(e)
        else:
            temps: dict[int, int | None] = {}
            for idx, e in fields:
                ty = self.emit(e)
                if ty is None:
                    temps[idx] = None
                else:
                    loc = self.alloc_local(ty)
                    self._local_set(loc)
                    temps[idx] = loc
            if tag is not None:
                self._const("i32", tag)
            for i in range(len(fields)):
                loc = temps[i]
                if loc is not None:
                    self._local_get(loc)
        self.code.extend(b"\xfb\x00" + uleb(layout))
        return result_ref

    def _access_element(
        self,
        receiver: tir.Expr,
        index: tir.Expr,
        value: tir.Expr | None,
    ) -> WasmType | None:
        recv_ty = self.sub(receiver.type)
        assert isinstance(recv_ty, tir.ArrayType | tir.SpanType)
        element = recv_ty.element
        stored = self.compiler.ir_type(element)
        storage = self.compiler.storage(element)
        packed = element == tir.UINT8
        if self.compiler.zero_size(recv_ty):
            assert isinstance(recv_ty, tir.ArrayType)
            self.emit_drop(receiver)
            at = self.alloc_local(I32)
            self.emit(index)
            self._local_set(at)
            if value is not None:
                self.emit_drop(value)
            res_ty = None if value is not None else stored
            self._local_get(at)
            self._const("i32", recv_ty.length)
            self.code.append(0x4F)  # i32.ge_u
            self.code.append(0x04)
            self.code.extend(encode_blocktype(res_ty))
            self.code.append(0x00)
            self.code.append(0x05)
            if res_ty is not None:
                self.code.append(0x00)
            self.code.append(0x0B)
            return res_ty
        if isinstance(recv_ty, tir.ArrayType):
            if value is not None:
                if stored is None:
                    self.emit_drop(receiver)
                    self.emit_drop(index)
                    self.emit_drop(value)
                    return None
                self.emit(receiver)
                self.emit(index)
                self.emit(value)
                self.code.extend(b"\xfb\x0e" + uleb(storage))
                return None
            assert stored is not None
            self.emit(receiver)
            self.emit(index)
            self.code.extend((b"\xfb\x0d" if packed else b"\xfb\x0b") + uleb(storage))
            return stored
        span = self.compiler.layout_of(recv_ty)
        held = self.alloc_local(Ref(span))
        self.emit(receiver)
        self._local_set(held)
        at = self.alloc_local(I32)
        self.emit(index)
        self._local_set(at)
        val_loc: int | None = None
        if value is not None:
            val_ty = self.emit(value)
            if val_ty is not None:
                val_loc = self.alloc_local(val_ty)
                self._local_set(val_loc)
        res_ty = None if value is not None else stored
        self._local_get(at)
        self._local_get(held)
        self._struct_get(span, SPAN_LENGTH)
        self.code.append(0x4F)  # i32.ge_u
        self.code.append(0x04)
        self.code.extend(encode_blocktype(res_ty))
        self.code.append(0x00)
        self.code.append(0x05)
        if value is not None:
            if val_loc is not None:
                self._local_get(held)
                self._struct_get(span, SPAN_ARRAY)
                self._local_get(held)
                self._struct_get(span, SPAN_OFFSET)
                self._local_get(at)
                self.code.append(0x6A)  # i32.add
                self._local_get(val_loc)
                self.code.extend(b"\xfb\x0e" + uleb(storage))
        elif stored is not None:
            self._local_get(held)
            self._struct_get(span, SPAN_ARRAY)
            self._local_get(held)
            self._struct_get(span, SPAN_OFFSET)
            self._local_get(at)
            self.code.append(0x6A)
            self.code.extend((b"\xfb\x0d" if packed else b"\xfb\x0b") + uleb(storage))
        self.code.append(0x0B)
        return res_ty

    def _join(
        self, literals: tuple[bytes, ...], arguments: tuple[tir.Expr, ...]
    ) -> WasmType:
        if not arguments:
            return self._emit_text(literals[0])
        if len(arguments) == 1 and not any(literals):
            ty = self.emit(arguments[0])
            assert ty is not None
            return ty
        span = self.compiler.layout_of(tir.BYTES)
        held = tuple(self._eval_to_local(a, Ref(span)) for a in arguments)
        return self._join_locals(literals, held)

    def _eval_to_local(self, node: tir.Expr, ty: WasmType) -> int:
        loc = self.alloc_local(ty)
        self.emit(node)
        self._local_set(loc)
        return loc

    def _join_locals(
        self, literals: tuple[bytes, ...], held: tuple[int, ...]
    ) -> WasmType:
        span = self.compiler.layout_of(tir.BYTES)
        storage = self.compiler.storage(tir.UINT8)
        data_idx = self.compiler.constant(b"".join(literals))
        at = tuple(self.alloc_local(I32) for _ in held)
        total = self.alloc_local(I32)
        joined = self.alloc_local(Ref(storage))

        for i in range(len(held)):
            if i == 0:
                self._const("i32", len(literals[0]))
            else:
                self._local_get(at[i - 1])
                self._local_get(held[i - 1])
                self._struct_get(span, SPAN_LENGTH)
                self.code.append(0x6A)
                if literals[i]:
                    self._const("i32", len(literals[i]))
                    self.code.append(0x6A)
            self._local_set(at[i])

        last = len(held) - 1
        self._local_get(at[last])
        self._local_get(held[last])
        self._struct_get(span, SPAN_LENGTH)
        self.code.append(0x6A)
        if literals[last + 1]:
            self._const("i32", len(literals[last + 1]))
            self.code.append(0x6A)
        self._local_set(total)

        self._local_get(total)
        self.code.extend(b"\xfb\x07" + uleb(storage))
        self._local_set(joined)

        def emit_lit(idx: int, push_dst_offset: bool) -> None:
            length = len(literals[idx])
            if not length:
                return
            start = sum(map(len, literals[:idx]))
            self._local_get(joined)
            if not push_dst_offset:
                self._const("i32", 0)
            else:
                self._local_get(at[idx - 1])
                self._local_get(held[idx - 1])
                self._struct_get(span, SPAN_LENGTH)
                self.code.append(0x6A)
            self._const("i32", start)
            self._const("i32", length)
            self.code.extend(b"\xfb\x12" + uleb(storage) + uleb(data_idx))

        emit_lit(0, False)
        for i, val_loc in enumerate(held):
            self._local_get(joined)
            self._local_get(at[i])
            self._local_get(val_loc)
            self._struct_get(span, SPAN_ARRAY)
            self._local_get(val_loc)
            self._struct_get(span, SPAN_OFFSET)
            self._local_get(val_loc)
            self._struct_get(span, SPAN_LENGTH)
            s_idx = uleb(storage)
            self.code.extend(b"\xfb\x11" + s_idx + s_idx)
            emit_lit(i + 1, True)

        self._local_get(joined)
        self._const("i32", 0)
        self._local_get(total)
        self.code.extend(b"\xfb\x00" + uleb(span))
        return Ref(span)

    def _view(self, node: tir.ViewCall) -> WasmType | None:
        recv_ty = self.sub(node.receiver.type)
        match node.kind:
            case "utf8":
                return self.emit(node.receiver)
            case "len":
                if isinstance(recv_ty, tir.ArrayType):
                    self.emit_drop(node.receiver)
                    self._const("i32", recv_ty.length)
                    return I32
                self.emit(node.receiver)
                self._struct_get(self.compiler.layout_of(recv_ty), SPAN_LENGTH)
                return I32
            case "span":
                assert isinstance(recv_ty, tir.ArrayType)
                span = self.compiler.layout_of(tir.SpanType(recv_ty.element))
                if self.emit(node.receiver) is None:
                    storage = self.compiler.storage(recv_ty.element)
                    self.code.extend(b"\xfb\x08" + uleb(storage) + uleb(0))
                self._const("i32", 0)
                self._const("i32", recv_ty.length)
                self.code.extend(b"\xfb\x00" + uleb(span))
                return Ref(span)
            case "subspan":
                assert isinstance(recv_ty, tir.SpanType)
                span = self.compiler.layout_of(recv_ty)
                span_ref = Ref(span)
                held = self._eval_to_local(node.receiver, span_ref)
                start = self._eval_to_local(node.arguments[0], I32)
                count = self._eval_to_local(node.arguments[1], I32)
                # (start > length) | (count > length - start)
                self._local_get(start)
                self._local_get(held)
                self._struct_get(span, SPAN_LENGTH)
                self.code.append(0x4B)  # i32.gt_u
                self._local_get(count)
                self._local_get(held)
                self._struct_get(span, SPAN_LENGTH)
                self._local_get(start)
                self.code.append(0x6B)  # i32.sub
                self.code.append(0x4B)  # i32.gt_u
                self.code.append(0x72)  # i32.or
                self.code.append(0x04)
                self.code.extend(encode_blocktype(span_ref))
                self.code.append(0x00)
                self.code.append(0x05)
                self._local_get(held)
                self._struct_get(span, SPAN_ARRAY)
                self._local_get(held)
                self._struct_get(span, SPAN_OFFSET)
                self._local_get(start)
                self.code.append(0x6A)
                self._local_get(count)
                self.code.extend(b"\xfb\x00" + uleb(span))
                self.code.append(0x0B)
                return span_ref
            case "concat":
                span = self.compiler.layout_of(tir.BYTES)
                span_ref = Ref(span)
                a = self._eval_to_local(node.receiver, span_ref)
                b = self._eval_to_local(node.arguments[0], span_ref)
                self._local_get(a)
                self._struct_get(span, SPAN_LENGTH)
                self.code.append(0x45)  # i32.eqz
                self.code.append(0x04)
                self.code.extend(encode_blocktype(span_ref))
                self._local_get(b)
                self.code.append(0x05)
                self._local_get(b)
                self._struct_get(span, SPAN_LENGTH)
                self.code.append(0x45)
                self.code.append(0x04)
                self.code.extend(encode_blocktype(span_ref))
                self._local_get(a)
                self.code.append(0x05)
                self._join_locals((b"", b"", b""), (a, b))
                self.code.append(0x0B)
                self.code.append(0x0B)
                return span_ref

    def _closure(self, node: tir.Closure) -> WasmType:
        fn_type = self.sub(node.type)
        assert isinstance(fn_type, tir.FnType)
        self.closures_made += 1
        loc = node.loc
        name = (
            f"{self.fn_name}.closure@{loc.span.beg.line + 1}:{loc.span.beg.column + 1}"
            f"#{self.closures_made}"
        )
        base = self.compiler.layout_of(fn_type)
        code_sig = self.compiler.layout_index[
            self.compiler.layouts[base].name + ".code"
        ]
        cap_types = tuple(self.sub(c.type) for c in node.captures)
        env_idx = self.compiler.reserve_layout(name + ".env")
        self.compiler.layouts[env_idx] = StructLayout(
            name + ".env",
            (Func(code_sig), *self.compiler.stored(cap_types)),
            parent=base,
        )
        params: list[WasmType] = [Ref(base)]
        inner_locals: dict[int, int | None] = {}
        for p, p_ty in zip(node.params, fn_type.params, strict=True):
            ir_ty = self.compiler.ir_type(p_ty)
            if ir_ty is not None:
                inner_locals[p.id] = len(params)
                params.append(ir_ty)
            else:
                inner_locals[p.id] = None
        inner = FnEmitter(
            compiler=self.compiler,
            fn_name=name,
            env=self.env,
            param_count=len(params),
            locals_map=inner_locals,
            capture_layout=env_idx,
            capture_types=cap_types,
        )
        if any(not self.compiler.zero_size(t) for t in cap_types):
            env_local = inner.alloc_local(Ref(env_idx))
            inner.capture_env_local = env_local
            inner._local_get(0)
            inner.code.extend(b"\xfb\x17" + sleb(env_idx))
            inner._local_set(env_local)
        inner.emit(node.body)
        inner.code.append(0x0B)
        self.compiler.defined.append(
            CompiledFunc(
                name,
                tuple(params),
                self.compiler.ir_type(fn_type.result),
                tuple(inner.extra_locals),
                inner.finish(),
                signature=code_sig,
            )
        )
        self.compiler.ref_funcs[name] = None
        self.code.append(0xD2)
        self.emit_func_idx(name)
        for cap in node.captures:
            self.emit(cap)
        self.code.extend(b"\xfb\x00" + uleb(env_idx))
        return Ref(base)

    def _call_closure(
        self,
        callee: tir.Expr,
        arguments: tuple[tir.Expr, ...],
        result_ty: tir.Type,
    ) -> WasmType | None:
        fn_type = self.sub(callee.type)
        base = self.compiler.layout_of(fn_type)
        code_sig = self.compiler.layout_index[
            self.compiler.layouts[base].name + ".code"
        ]
        held = self._eval_to_local(callee, Ref(base))
        self._local_get(held)
        for arg in arguments:
            self.emit(arg)
        self._local_get(held)
        self._struct_get(base, 0)
        self.code.append(0x14)
        self.code.extend(uleb(code_sig))
        return self.compiler.ir_type(result_ty)

    def _call(self, node: tir.Call) -> WasmType | None:
        impl_args = tuple(self.sub(a) for a in node.impl_args)
        method_args = tuple(self.sub(a) for a in node.method_args)
        impl_env = dict(zip(node.impl.formals, impl_args, strict=True))
        receiver_ty = tir.substitute(node.impl.target, impl_env)
        name = self.compiler.request(
            Spec(node.method, node.impl, receiver_ty, impl_args, method_args)
        )
        if node.receiver is not None:
            self.emit(node.receiver)
        for arg in node.arguments:
            self.emit(arg)
        self.code.append(0x10)
        self.emit_func_idx(name)
        return self.compiler.ir_type(self.sub(node.type))

    def _trait_call(self, node: tir.TraitCall) -> WasmType | None:
        receiver_ty = self.sub(node.receiver_type)
        method_args = tuple(self.sub(a) for a in node.method_args)
        impl, impl_args = self.compiler.resolve_trait_impl(node.trait, receiver_ty)
        method = impl.methods.get(node.method) or node.trait.methods[node.method]
        name = self.compiler.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        if node.receiver is not None:
            self.emit(node.receiver)
        for arg in node.arguments:
            self.emit(arg)
        self.code.append(0x10)
        self.emit_func_idx(name)
        return self.compiler.ir_type(self.sub(node.type))

    #
    # Primitive instruction helpers
    #

    def _local_get(self, idx: int) -> None:
        self.code.append(0x20)
        self.code.extend(uleb(idx))

    def _local_set(self, idx: int) -> None:
        self.code.append(0x21)
        self.code.extend(uleb(idx))

    def _struct_get(self, layout: int, slot: int) -> None:
        self.code.extend(b"\xfb\x02" + uleb(layout) + uleb(slot))

    def _br(self, target: str) -> None:
        depth = (
            len(self.labels)
            - 1
            - next(
                i for i in reversed(range(len(self.labels))) if self.labels[i] == target
            )
        )
        self.code.append(0x0C)
        self.code.extend(uleb(depth))

    def _const(self, valtype: ValType, value: int | float) -> None:
        match valtype:
            case "i32":
                n = int(value) & 0xFFFFFFFF
                if n >= 0x80000000:
                    n -= 0x100000000
                self.code.append(0x41)
                self.code.extend(sleb(n))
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

    def _unary(
        self, op: vocab.UnaryOperator, prim: vocab.PrimitiveType, operand: tir.Expr
    ) -> None:
        v = VALTYPES[prim]
        match op:
            case "+":
                self.emit(operand)
            case "-" if prim in vocab.FLOATS:
                self.emit(operand)
                self.code.append(0x8C if v == "f32" else 0x9A)
            case "-":
                self._const(v, 0)
                self.emit(operand)
                self.code.append(0x6B if v == "i32" else 0x7D)
                self._wrap(prim)
            case "~":
                self.emit(operand)
                self._const(v, -1)
                self.code.append(0x73 if v == "i32" else 0x85)
                self._wrap(prim)
            case "!":
                self.emit(operand)
                self.code.append(0x45)

    def _binary(
        self,
        op: vocab.BinaryOperator,
        prim: vocab.PrimitiveType,
        left: tir.Expr,
        right: tir.Expr,
    ) -> None:
        v = VALTYPES[prim]
        signed = prim in vocab.SIGNED
        self.emit(left)
        self.emit(right)
        if op in ("<<", ">>") and prim in vocab.WIDTHS:
            self._const("i32", vocab.WIDTHS[prim] - 1)
            self.code.append(0x71)
        self.code.append(binary_opcode(op, v, signed))
        if op in ("+", "-", "*", "%", "<<", ">>", "&", "|", "^"):
            self._wrap(prim)

    def _convert(
        self, src: vocab.PrimitiveType, dst: vocab.PrimitiveType, value: tir.Expr
    ) -> None:
        self.emit(value)
        if src == dst:
            return
        s, v = VALTYPES[src], VALTYPES[dst]
        from_u = src in vocab.UNSIGNED
        to_u = dst in vocab.UNSIGNED
        match src in vocab.FLOATS, dst in vocab.FLOATS:
            case False, False if s == v:
                pass
            case False, False:
                self.code.append((0xAD if from_u else 0xAC) if v == "i64" else 0xA7)
            case False, True:
                self.code.append(INT_TO_FLOAT[(s, v, from_u)])
            case True, False:
                if dst in vocab.WIDTHS:
                    low, high = vocab.limits(dst)
                    self._const(s, float(low))
                    self.code.append(0x97 if s == "f32" else 0xA5)
                    self._const(s, float(high))
                    self.code.append(0x96 if s == "f32" else 0xA4)
                self.code.extend(b"\xfc" + uleb(FLOAT_TO_INT[(s, v, to_u)]))
            case True, True:
                self.code.append(0xBB if v == "f64" else 0xB6)
        self._wrap(dst)

    def _wrap(self, prim: vocab.PrimitiveType) -> None:
        match prim:
            case "Int8":
                self.code.append(0xC0)
            case "Int16":
                self.code.append(0xC1)
            case "UInt8":
                self._const("i32", 255)
                self.code.append(0x71)
            case "UInt16":
                self._const("i32", 65535)
                self.code.append(0x71)
            case _:
                pass


#
# Binary encoding tables and primitives
#


SPECIALIZATION_LIMIT = 512

SPAN_ARRAY = 0
SPAN_OFFSET = 1
SPAN_LENGTH = 2

I32 = Scalar("i32")

VALTYPES: Mapping[vocab.PrimitiveType, ValType] = {
    "Int8": "i32",
    "Int16": "i32",
    "Int32": "i32",
    "Int64": "i64",
    "UInt8": "i32",
    "UInt16": "i32",
    "UInt32": "i32",
    "UInt64": "i64",
    "USize": "i32",
    "Float32": "f32",
    "Float64": "f64",
    "Bool": "i32",
}

SCALAR_BYTES: Mapping[ValType, bytes] = {
    "i32": b"\x7f",
    "i64": b"\x7e",
    "f32": b"\x7d",
    "f64": b"\x7c",
}

I32_OPS: Mapping[tuple[vocab.BinaryOperator, bool], int] = {
    ("==", True): 0x46,
    ("==", False): 0x46,
    ("!=", True): 0x47,
    ("!=", False): 0x47,
    ("<", True): 0x48,
    ("<", False): 0x49,
    (">", True): 0x4A,
    (">", False): 0x4B,
    ("<=", True): 0x4C,
    ("<=", False): 0x4D,
    (">=", True): 0x4E,
    (">=", False): 0x4F,
    ("+", True): 0x6A,
    ("+", False): 0x6A,
    ("-", True): 0x6B,
    ("-", False): 0x6B,
    ("*", True): 0x6C,
    ("*", False): 0x6C,
    ("/", True): 0x6D,
    ("/", False): 0x6E,
    ("%", True): 0x6F,
    ("%", False): 0x70,
    ("&", True): 0x71,
    ("&", False): 0x71,
    ("|", True): 0x72,
    ("|", False): 0x72,
    ("^", True): 0x73,
    ("^", False): 0x73,
    ("<<", True): 0x74,
    ("<<", False): 0x74,
    (">>", True): 0x75,
    (">>", False): 0x76,
}

I64_OPS: Mapping[tuple[vocab.BinaryOperator, bool], int] = {
    ("==", True): 0x51,
    ("==", False): 0x51,
    ("!=", True): 0x52,
    ("!=", False): 0x52,
    ("<", True): 0x53,
    ("<", False): 0x54,
    (">", True): 0x55,
    (">", False): 0x56,
    ("<=", True): 0x57,
    ("<=", False): 0x58,
    (">=", True): 0x59,
    (">=", False): 0x5A,
    ("+", True): 0x7C,
    ("+", False): 0x7C,
    ("-", True): 0x7D,
    ("-", False): 0x7D,
    ("*", True): 0x7E,
    ("*", False): 0x7E,
    ("/", True): 0x7F,
    ("/", False): 0x80,
    ("%", True): 0x81,
    ("%", False): 0x82,
    ("&", True): 0x83,
    ("&", False): 0x83,
    ("|", True): 0x84,
    ("|", False): 0x84,
    ("^", True): 0x85,
    ("^", False): 0x85,
    ("<<", True): 0x86,
    ("<<", False): 0x86,
    (">>", True): 0x87,
    (">>", False): 0x88,
}

F32_OPS: Mapping[vocab.BinaryOperator, int] = {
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
}

F64_OPS: Mapping[vocab.BinaryOperator, int] = {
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


def binary_opcode(op: vocab.BinaryOperator, v: ValType, signed: bool) -> int:
    match v:
        case "i32":
            return I32_OPS[(op, signed)]
        case "i64":
            return I64_OPS[(op, signed)]
        case "f32":
            return F32_OPS[op]
        case "f64":
            return F64_OPS[op]


def encode_layout(layout: Layout) -> bytes:
    match layout:
        case StructLayout(fields=fields, parent=parent, open=open_):
            comp = b"\x5f" + vec([encode_valtype(f) + b"\x01" for f in fields])
            if parent is not None:
                return b"\x4f\x01" + uleb(parent) + comp
            if open_:
                return b"\x50\x00" + comp
            return comp
        case ArrayLayout(element=element, packed=packed):
            return b"\x5e" + (b"\x78" if packed else encode_valtype(element)) + b"\x01"
        case SigLayout(params=params, result=result):
            return encode_func_type(params, result)


def encode_func_type(params: tuple[WasmType, ...], result: WasmType | None) -> bytes:
    p = vec([encode_valtype(t) for t in params])
    r = vec([] if result is None else [encode_valtype(result)])
    return b"\x60" + p + r


def encode_valtype(type_: WasmType) -> bytes:
    match type_:
        case Scalar(valtype=v):
            return SCALAR_BYTES[v]
        case Ref(layout=idx):
            return b"\x63" + sleb(idx)
        case Func(signature=idx):
            return b"\x64" + sleb(idx)


def encode_blocktype(type_: WasmType | None) -> bytes:
    return b"\x40" if type_ is None else encode_valtype(type_)


def encode_locals(types: tuple[WasmType, ...]) -> bytes:
    groups: list[bytes] = []
    index = 0
    while index < len(types):
        current = types[index]
        count = 1
        while index + count < len(types) and types[index + count] == current:
            count += 1
        groups.append(uleb(count) + encode_valtype(current))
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
