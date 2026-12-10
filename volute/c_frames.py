"""Emit resumable C functions with the synchronous backend's MIR operations."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import override

from . import c, mir, suspend

__all__ = ["FrameEmitter", "runtime_header", "runtime_source", "start_signature"]

RUNTIME = Path(__file__).with_name("rt")


def runtime_header() -> str:
    return (RUNTIME / "task.h").read_text()


def runtime_source() -> str:
    return (RUNTIME / "task.c").read_text().removeprefix('#include "task.h"\n')


def start_signature(module: c.Emitter, fn: mir.Function) -> str:
    params = [
        "VoluteTask *task",
        "VoluteScheduler *scheduler",
        "void *stack",
        "size_t capacity",
        "void *result",
    ]
    for i in fn.param_locals:
        vt = fn.locals[i].layout.scalar
        params.append(
            f"{c.c_type(vt) if vt else 'uintptr_t'} {c.local_name(fn.locals[i])}"
        )
    return c.prototype("void", module.names[fn.name] + "_start", params)


@dataclass
class FrameEmitter(c.FunctionEmitter):
    plan: suspend.Plan

    @property
    def name(self) -> str:
        return self.module.names[self.fn.name]

    def declarations(self) -> str:
        locals_ = c.FunctionEmitter(self.module, self.fn)
        fields = ["VoluteFrame header;", "void *result;"]
        for local in self.fn.locals:
            if local.id == self.fn.ret_slot:
                fields.append(
                    f"_Alignas({local.layout.align}) unsigned char {c.local_name(local)}[{local.layout.size}];"
                )
            else:
                fields.append(locals_.declaration(local) + ";")
        return "\n".join(
            (
                "typedef struct {",
                *c.indent(fields),
                f"}} {self.name}_frame;",
                f"static void {self.name}_step(VoluteTask *, VoluteFrame *);",
                f"static void {self.name}_drop(VoluteFrame *);",
            )
        )

    @override
    def value(self, local: int) -> str:
        return f"f->{super().value(local)}"

    @override
    def address(self, local: int, offset: int = 0) -> str:
        if local == self.fn.ret_slot:
            base = f"(uintptr_t){self.value(local)}"
            return f"({base} + {offset})" if offset else base
        return super().address(local, offset)

    @override
    def body(self) -> str:
        cast_frame = f"{self.name}_frame *f = ({self.name}_frame *)frame;"
        dispatch = ["case 0: break;"]
        dispatch.extend(
            f"case {site.returned}: goto resumed{site.returned};"
            for site in self.plan.sites.values()
        )
        step = c.function(
            f"static void {self.name}_step(VoluteTask *task, VoluteFrame *frame)",
            [
                cast_frame,
                "switch (frame->pc) {",
                *c.indent(dispatch),
                "default: abort();",
                "}",
                *self.statements(self.fn.body),
            ],
        )
        groups: dict[frozenset[int], list[int]] = defaultdict(list)
        for pc, live in self.plan.owners.items():
            if live:
                groups[live].append(pc)
        drops: list[str] = []
        for live, pcs in groups.items():
            drops.extend(f"case {pc}:" for pc in pcs)
            for i in sorted(live, reverse=True):
                drops.extend(c.indent(super().statement(mir.Drop(i))))
            drops.append("    break;")
        drop = c.function(
            f"static void {self.name}_drop(VoluteFrame *frame)",
            [
                cast_frame,
                "switch (frame->pc) {",
                *c.indent(drops),
                "default: break;",
                "}",
            ]
            if groups
            else ["(void)frame;"],
        )
        bodies = [step, drop]
        if self.fn.export is not None:
            lines = [
                f"{self.name}_frame *child = ({self.name}_frame *)volute_task_start(task, scheduler, stack, capacity, sizeof *child, {self.name}_step, {self.name}_drop);",
                "if (!child) return;",
                "child->result = result;",
            ]
            for param in self.fn.param_locals:
                lines.append(
                    init_arg(self.fn.locals[param], c.local_name(self.fn.locals[param]))
                )
            bodies.append(c.function(start_signature(self.module, self.fn), lines))
        return "\n\n".join(bodies)

    @override
    def statement(self, stmt: mir.Stmt) -> Iterator[str]:
        if isinstance(stmt, mir.Call) and (site := self.plan.sites.get(id(stmt))):
            yield from self.suspend_call(stmt, site)
        elif isinstance(stmt, mir.Return):
            ret = self.fn.ret_slot
            if stmt.value is not None:
                val = self.value(stmt.value)
                yield f"if (f->result) memcpy(f->result, &{val}, sizeof {val});"
            elif ret is not None:
                layout = self.fn.locals[ret].layout
                yield f"if (f->result) vl_copy((uintptr_t)f->result, {self.address(ret)}, {layout.size});"
                if layout.arc:
                    yield f"else {self.module.arc_helper(layout.arc, False)}({self.address(ret)});"
            yield "volute_return(task);"
            yield "return;"
        else:
            yield from super().statement(stmt)

    def suspend_call(self, call: mir.Call, site: suspend.Site) -> Iterator[str]:
        result = "NULL"
        dst = call.dst
        if dst is not None:
            if dst == self.fn.ret_slot or self.fn.locals[dst].storage == "slot":
                result = f"(void *){self.address(dst)}"
            else:
                result = f"&{self.value(dst)}"
        name = self.module.names[call.callee]
        args = [
            self.address(a) if self.fn.locals[a].storage == "slot" else self.value(a)
            for a in call.args
        ]
        yield "{"
        yield f"    frame->pc = {site.before};"
        if plan := self.module.plans.get(call.callee):
            callee = plan.function
            yield f"    {name}_frame *child = ({name}_frame *)volute_push(task, sizeof *child, {name}_step, {name}_drop, {site.returned});"
            yield "    if (!child) return;"
            yield f"    child->result = {result};"
            for param, arg in zip(callee.param_locals, args, strict=True):
                yield "    " + init_arg(callee.locals[param], arg)
            yield f"    frame->pc = {site.parked};"
        else:
            yield f"    VoluteTicket *ticket = volute_wait(task, {site.returned}, {result});"
            yield "    if (!ticket) return;"
            yield f"    frame->pc = {site.parked};"
            yield f"    {name}({', '.join(['ticket', *args])});"
        yield "    return;"
        yield "}"
        yield f"resumed{site.returned}: ;"
        if site.returns_never:
            yield "abort();"


def init_arg(param: mir.LocalDecl, arg: str) -> str:
    if param.storage == "slot":
        return f"vl_copy((uintptr_t)child->{c.local_name(param)}, {arg}, {param.layout.size});"
    return f"child->{c.local_name(param)} = {arg};"
