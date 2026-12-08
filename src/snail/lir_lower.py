"""Lower each method `main` reaches, once for each set of type arguments it
is called at and each way it is called.

One walk of an elaborated body (mir.py), `Body`, visits each expression's
parts and hands what they came to to the `Lowerer`, which answers the
expression's lowered form. A type parameter stands for a type here: the types
of the elaborated tree are instantiated as the walk reads them, and every
value is laid out.
"""

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import reduce
from typing import Literal

from . import builtins, lir, mir, types
from .feedback import Loc, UserError
from .scopes import TAG_BYTES, Builtin, Context, Layout, Method

__all__ = ["lower"]


#
# Public API
#


def lower(context: Context, elaborated: mir.Program) -> lir.Executable:
    program = Program(context, elaborated)
    program.lower_entry()
    return lir.Executable(
        tuple(program.functions.values()),
        tuple(program.statics),
        tuple(program.table),
        program.pointer.valtype,
    )


#
# The program and its specializations
#


@dataclass
class Program:
    """Everything lowered so far, and the specializations still to lower.

    A call requests a specialization that `lower_requested` lowers later, and
    a function the compiler writes is named at once and its body made there.
    """

    context: Context
    elaborated: mir.Program
    functions: dict[str, lir.Function] = field(default_factory=dict)
    # How many specializations are lowered, and how many functions the
    # compiler writes: a type that grows without end stops at a bound.
    specialized: int = 0
    generated: int = 0
    # The functions the compiler writes whose bodies are still to make.
    generating: list[tuple[str, Callable[[], lir.Expr]]] = field(
        default_factory=lambda: list[tuple[str, Callable[[], lir.Expr]]]()
    )
    # The module's data: each text literal's address, each static block's
    # address, and the bytes so far.
    texts: dict[bytes, int] = field(default_factory=dict)
    blocks: dict[bytes, int] = field(default_factory=dict)
    statics: list[lir.Data] = field(default_factory=list)
    # The functions closures name by index, in index order.
    table: dict[str, int] = field(default_factory=dict)
    pending: list[Specialization] = field(default_factory=list)
    requested: dict[str, Specialization] = field(default_factory=dict)
    constants: dict[types.ConstDecl, Typed] = field(default_factory=dict)

    @property
    def pointer(self) -> lir.Scalar:
        return self.context.pointer

    @property
    def word(self) -> int:
        return self.context.word

    #
    # Entry and specializations
    #

    def lower_entry(self) -> None:
        main = self.elaborated.main
        function = self.elaborated.functions[main.node, ()]
        root = Specialization(function, main, ())
        self.request_specialization(root)
        self.lower_requested()
        self.export_main(root.name, function.result)
        # The functions that release what an entry's wrapper releases.
        self.lower_requested()

    def export_main(self, name: str, result: types.Type) -> None:
        """Export the entry as `main`. One that answers a memory value or a
        box is wrapped: the host does not say where to put a result, and
        nobody would release it."""
        if not self.in_memory(result) and not self.context.holds_block(result):
            self.functions[name] = replace(self.functions[name], export="main")
            return
        slots = Slots(self.pointer)
        body = self.call_then_release(name, result, slots)
        self.functions["@main"] = lir.Function(
            "@main", (), lir.Empty(), body, export="main", frame=slots.frame
        )

    def call_then_release(
        self,
        name: str,
        result: types.Type,
        slots: Slots,
    ) -> lir.Expr:
        """Call the entry and release what it answers. The answer is named,
        so the call runs when there is nothing to release. The release may
        read the answer in this frame, so it is not a tail call, which would
        give the frame up first."""
        into = (
            slots.take(self.context.layout(result)) if self.in_memory(result) else None
        )
        called = lir.Call(name, (), self.pointer, into)
        answer = slots.local(self.pointer)
        released = lir.Seq(self.drop(result, answer), lir.Nothing())
        return lir.Let(answer.name, called, released)

    def request_specialization(self, specialization: Specialization) -> None:
        self.requested[specialization.name] = specialization
        self.pending.append(specialization)

    def lower_requested(self) -> None:
        """Lower each specialization requested, and make the body of each
        function the compiler writes, until none is left of either."""
        while self.pending or self.generating:
            if self.generating:
                name, body = self.generating.pop()
                self.functions[name] = replace(self.functions[name], body=body())
            elif (specialization := self.pending.pop()).name not in self.functions:
                self.lower_specialization(specialization)

    def lower_specialization(self, specialization: Specialization) -> None:
        self.specialized += 1
        if self.specialized > SPECIALIZATION_LIMIT:
            raise UserError(
                specialization.method.node.loc,
                "specialization-limit",
                f"more than {SPECIALIZATION_LIMIT} specializations;"
                " does a generic method call itself at a growing type?",
            )
        self.functions[specialization.name] = self.lower_method(specialization)

    def lower_method(self, specialization: Specialization) -> lir.Function:
        method, function = specialization.method, specialization.function
        name, into = specialization.name, specialization.into
        arguments = method.type_arguments(specialization.arguments)
        slots = Slots(self.pointer)
        parameters = tuple(
            (p.name, types.instantiate(p.type, arguments)) for p in function.parameters
        )
        result = types.instantiate(function.result, arguments)
        given, values = self.function_parameters(parameters, slots)
        taken, returned = self.with_result_parameter(given, result)
        if into:
            taken, returned = (*taken, lir.Local(INTO, self.pointer)), lir.Empty()
        if function.body is None:
            return lir.Function(name, taken, returned, None, method.node.link_name)
        walk = Body(Lowerer(self, name, slots, dict(values)), arguments)
        made = walk.expr(function.body)
        body = FunctionEnd(self, result, slots, into).end(made.ir)
        return lir.Function(name, taken, returned, body, frame=slots.frame)

    def with_result_parameter(
        self,
        taken: tuple[lir.Local, ...],
        result: types.Type,
    ) -> tuple[tuple[lir.Local, ...], lir.Type]:
        """A function's Wasm parameters and result. A memory result is
        written where a last parameter says."""
        if self.in_memory(result):
            return (*taken, lir.Local(OUT, self.pointer)), lir.Empty()
        return taken, self.ir_type(result)

    def function_parameters(
        self,
        parameters: tuple[tuple[str, types.Type], ...],
        slots: Slots,
    ) -> tuple[tuple[lir.Local, ...], tuple[tuple[str, Typed], ...]]:
        """A function's Wasm parameters, and what each parameter's name reads.

        A scalar is a Wasm parameter, and so is the address of a memory value,
        which is read where the caller has it. The frame starts with room for
        each memory parameter all the same: a tail call moves a value there
        that would not outlive the caller's frame.
        """
        taken: list[lir.Local] = []
        values: list[tuple[str, Typed]] = []
        rooms = self.parameter_rooms(tuple(t for _, t in parameters), slots)
        for (name, type_), room in zip(parameters, rooms, strict=True):
            local = lir.Local(name, self.ir_type(type_))
            if not isinstance(local.type, lir.Empty):
                taken.append(local)
            if room is not None:
                slots.given[name] = (room.offset, type_)
            values.append((name, Typed(local, type_)))
        return tuple(taken), tuple(values)

    def parameter_rooms(
        self,
        parameters: tuple[types.Type, ...],
        slots: Slots,
    ) -> tuple[lir.Frame | None, ...]:
        """Take the room a frame keeps for each memory parameter of a
        function, in order: the callee's frame takes it, and the caller works
        out where a tail call moves its arguments the same way."""
        return tuple(
            slots.take(self.context.layout(t)) if self.in_memory(t) else None
            for t in parameters
        )

    #
    # Builtins
    #

    def lower_builtin(
        self,
        method: Builtin,
        slots: Slots,
        receiver: lir.Expr,
        arguments: tuple[lir.Expr, ...],
        site: str,
    ) -> lir.Expr:
        match method.name, method.receiver:
            case "utf8", _:
                # A text is laid out as the span of its bytes.
                return receiver
            case "concat", _:
                return self.concat(slots, receiver, arguments[0], site)
            case "len", types.ArrayType() as array:
                return lir.Seq(receiver, lir.Const(self.pointer, array.count))
            case "len", _:
                return self.read_word(receiver, 2)
            case "span", types.ArrayType() as array:
                return self.span_of_array(slots, receiver, array, site)
            case "span", types.BoxType(element=types.ArrayType() as array):
                return self.span_of_boxed_array(slots, receiver, array)
            case "make", types.SpanType(element=element):
                return self.make_span(slots, element, arguments[0], arguments[1], site)
            case "subspan", _:
                return self.subspan(slots, receiver, arguments, site)
            case "set", types.SpanType(element=element):
                index, value = arguments
                return self.span_set(element, receiver, index, value, site)
            case "cast", _:
                return self.reinterpret(slots, method.receiver, method.result, receiver)
            case _:
                raise AssertionError(method.name)

    def concat(
        self,
        slots: Slots,
        left: lir.Expr,
        right: lir.Expr,
        site: str,
    ) -> lir.Expr:
        """`a.concat(b)`: a's bytes then b's, copied into a new boxed array."""
        return self.join_texts(slots, (b"", b"", b""), (left, right), site)

    def join_texts(
        self,
        slots: Slots,
        literals: tuple[bytes, ...],
        values: tuple[lir.Expr, ...],
        site: str,
    ) -> lir.Expr:
        """One new text: `literals[0]`, `values[0]`, `literals[1]`, and so
        on."""
        data = self.static_data(b"".join(literals), 1) if any(literals) else 0
        join = TextJoin(self, literals, data, site)
        box = lir.Local(site, self.pointer)
        writes, slot = self.new_span(slots, box, 0, join.total)
        made = lir.Call("@alloc_bytes", (join.total,), self.pointer)
        copies = join.copies(box)
        filled = lir.Let(box.name, made, effects_then_value((*copies, *writes), slot))
        return let_each(join.bindings(values), filled)

    def span_bytes_address(self, span: lir.Expr) -> lir.Expr:
        """Where a span of bytes starts: past its box's two words, at its offset."""
        bytes_ = self.array_elements(self.read_word(span, 0))
        return self.arithmetic("add", bytes_, self.read_word(span, 1))

    def span_of_array(
        self,
        slots: Slots,
        array: lir.Expr,
        type_: types.ArrayType,
        site: str,
    ) -> lir.Expr:
        """A span over all of an array, which goes into a new box for it. The
        span owns the box."""
        size = self.context.layout(type_).size
        box = lir.Local(site + ".box", self.pointer)
        bytes_ = lir.Const(self.pointer, self.box_bytes(type_))
        made = lir.Call("@alloc", (bytes_,), self.pointer)
        elements = self.offset_address(box, self.box_header_bytes(type_))
        fill = self.copy_into_box(array, type_, elements) if size else (array,)
        writes, slot = self.new_span(slots, box, 0, type_.count)
        counts = self.new_boxed_array(box, type_.count)
        return lir.Let(
            box.name, made, effects_then_value((*counts, *fill, *writes), slot)
        )

    def copy_into_box(
        self,
        array: lir.Expr,
        type_: types.ArrayType,
        elements: lir.Expr,
    ) -> tuple[lir.Expr, ...]:
        """An array's bytes into a box, which then owns one more of each
        block they hold."""
        copied = lir.Copy(elements, array, self.context.layout(type_).size)
        if not self.context.holds_block(type_.element):
            return (copied,)
        each = self.each_function("keep", type_.element)
        count = lir.Const(self.pointer, type_.count)
        return copied, lir.Call(each, (elements, count), lir.Empty())

    def span_of_boxed_array(
        self,
        slots: Slots,
        box: lir.Expr,
        type_: types.ArrayType,
    ) -> lir.Expr:
        """A span over all of a boxed array: one more owner of the same box."""
        held = slots.local(self.pointer)
        writes, slot = self.new_span(slots, held, 0, type_.count)
        kept = lir.Call("@retain", (held,), lir.Empty())
        return lir.Let(held.name, box, effects_then_value((kept, *writes), slot))

    def make_span(
        self,
        slots: Slots,
        element: types.Type,
        count: lir.Expr,
        each: lir.Expr,
        site: str,
    ) -> lir.Expr:
        """`Span(T).make(count, each)`: a span over a new boxed array of
        `count` values, the one at each index what a closure answers for it.
        This is the one way to an array whose length is known only when the
        program runs; the span owns the box."""
        length = lir.Local(site + ".count", self.pointer)
        closure = lir.Local(site + ".each", self.pointer)
        box = lir.Local(site + ".box", self.pointer)
        operands = (
            self.array_elements(box),
            lir.Const(self.pointer, 0),
            length,
            closure_code(closure),
            self.read_word(closure, 1),
        )
        filled = lir.Call(self.make_each_function(element), operands, lir.Empty())
        writes, slot = self.new_span(slots, box, 0, length)
        effects = (*self.new_boxed_array(box, length), filled, *writes)
        made = self.allocate_boxed_array(element, length)
        body = lir.Let(box.name, made, effects_then_value(effects, slot))
        return lir.Let(length.name, count, lir.Let(closure.name, each, body))

    def make_each_function(self, element: types.Type) -> str:
        """The function that fills the values of a new array from an index on,
        each with what a closure answers for its index: a loop, written as a
        tail call. The closure is given as its code and its environment."""
        name = f"@make each {types.describe(element, qualified=True)}"
        if name not in self.functions:
            self.functions[name] = self.make_each(name, element)
        return name

    def make_each(self, name: str, element: types.Type) -> lir.Function:
        at, index = lir.Local("at", self.pointer), lir.Local("index", self.pointer)
        count, env = lir.Local("count", self.pointer), lir.Local("env", self.pointer)
        code = lir.Local("code", I32)
        slots = Slots(self.pointer)
        lowerer = Lowerer(self, name, slots, {})
        # The code owns the environment it is called with, and this loop
        # only reads the closure: one more owner for each call.
        kept = lir.Call("@retain", (env,), lir.Empty())
        given = (Typed(index, types.USIZE),)
        value = lowerer.call_function(code, False, given, element, env)
        stored = self.store_value(element, at, 0, value.ir)
        after = self.offset_address(at, self.context.layout(element).stride)
        rest = (after, self.arithmetic("add", index, 1), count, code, env)
        again = lir.Call(name, rest, lir.Empty())
        done = self.compare("eq", index, count)
        loop = lir.If(done, lir.Nothing(), effects_then_value((kept, stored), again))
        body = FunctionEnd(self, types.UNIT, slots).end(loop)
        taken = (at, index, count, code, env)
        return lir.Function(name, taken, lir.Empty(), body, frame=slots.frame)

    def subspan(
        self,
        slots: Slots,
        span: lir.Expr,
        arguments: tuple[lir.Expr, ...],
        site: str,
    ) -> lir.Expr:
        """`s.subspan(start, count)`: count values from start, within s's
        count: one more owner of the same boxed array."""
        held = lir.Local(site, self.pointer)
        start = lir.Local(site + ".start", self.pointer)
        count = lir.Local(site + ".count", self.pointer)
        box, had = self.read_word(held, 0), self.read_word(held, 2)
        past = self.compare("gt_u", start, had)
        beyond = self.compare("gt_u", count, self.arithmetic("sub", had, start))
        outside = lir.Builtin("(i32.or {0} {1})", (past, beyond), I32)
        offset = self.arithmetic("add", self.read_word(held, 1), start)
        writes, slot = self.new_span(slots, box, offset, count)
        kept = lir.Call("@retain", (box,), lir.Empty())
        made = effects_then_value((*writes, kept), slot)
        checked = lir.If(outside, lir.Unreachable(self.pointer), made)
        first, second = arguments
        return let_each(((held, span), (start, first), (count, second)), checked)

    def span_set(
        self,
        element: types.Type,
        span: lir.Expr,
        index: lir.Expr,
        value: lir.Expr,
        site: str,
    ) -> lir.Expr:
        """`s.set(index, value)`: replace one element of a span where its
        owner has it. The element is replaced in place when the span is the
        one owner of its boxed array, and the span is given a copy of the
        array first otherwise."""
        held = lir.Local(site, self.pointer)
        at = lir.Local(site + ".index", self.pointer)
        new = lir.Local(site + ".value", self.ir_type(element))
        target = lir.Local(site + ".box", self.pointer)
        start = lir.Local(site + ".start", self.pointer)
        stride = self.context.layout(element).stride
        where = self.array_element(target, self.arithmetic("add", start, at), stride)
        replaced = (
            self.drop(element, self.load_value(element, where)),
            self.store_value(element, where, 0, new),
        )
        outside = self.compare("ge_u", at, self.read_word(held, 2))
        changed = self.span_made_alone(element, held, target, start, site)
        done = let_each(changed, effects_in_turn(replaced))
        checked = lir.If(outside, lir.Unreachable(lir.Empty()), done)
        operands = ((held, span), (at, index), (new, value))
        return let_each(operands, checked)

    def span_made_alone(
        self,
        element: types.Type,
        held: lir.Local,
        target: lir.Local,
        start: lir.Local,
        site: str,
    ) -> tuple[tuple[lir.Local, lir.Expr], ...]:
        """Bind a span's boxed array and its offset into it, once the span
        is the array's one owner: as they are when it already is, and
        otherwise a copy of the array, which the span is rewritten to hold."""
        unique = lir.Local(site + ".unique", I32)
        alone = self.compare("eq", self.read_word(self.read_word(held, 0), 0), 1)
        copied = lir.Local(site + ".copied", self.pointer)
        rewritten = effects_then_value(
            (self.write_word(held, 0, copied), self.write_word(held, 1, 0)), copied
        )
        copy = lir.Let(copied.name, self.span_copy(element, held, site), rewritten)
        zero = lir.Const(self.pointer, 0)
        return (
            (unique, alone),
            (target, lir.If(unique, self.read_word(held, 0), copy)),
            (start, lir.If(unique, self.read_word(held, 1), zero)),
        )

    def span_copy(self, element: types.Type, held: lir.Local, site: str) -> lir.Expr:
        """A new boxed array with a span's elements, each with one more owner.
        The span gives up its owner of the old array."""
        fresh = lir.Local(site + ".fresh", self.pointer)
        box, offset = self.read_word(held, 0), self.read_word(held, 1)
        count = self.read_word(held, 2)
        stride = self.context.layout(element).stride
        source = self.array_element(box, offset, stride)
        elements = self.array_elements(fresh)
        copied = lir.Copy(elements, source, self.arithmetic("mul", count, stride))
        kept: lir.Expr = lir.Nothing()
        if self.context.holds_block(element):
            each = self.each_function("keep", element)
            kept = lir.Call(each, (elements, count), lir.Empty())
        left = lir.Call(self.release_array_function(element), (box,), lir.Empty())
        effects = (*self.new_boxed_array(fresh, count), copied, kept, left)
        made = self.allocate_boxed_array(element, count)
        return lir.Let(fresh.name, made, effects_then_value(effects, fresh))

    def allocate_boxed_array(self, element: types.Type, length: lir.Expr) -> lir.Expr:
        """A length whose bytes no memory could hold traps before any are
        asked for."""
        header = self.boxed_array_header
        most = ((1 << (8 * self.word - 1)) - header) // max(
            self.context.layout(element).stride, 1
        )
        size = self.boxed_array_bytes(element, length)
        made = lir.Call("@alloc", (size,), self.pointer)
        fits = self.compare("le_u", length, most)
        return lir.If(fits, made, lir.Unreachable(self.pointer))

    def new_span(
        self,
        slots: Slots,
        box: lir.Expr,
        offset: lir.Expr | int,
        count: lir.Expr | int,
    ) -> tuple[tuple[lir.Expr, ...], lir.Expr]:
        """A new span or text: what writes it, and its address. It is a boxed
        array, an offset into it, and a count."""
        slot = slots.take(self.context.layout(builtins.BYTES))
        writes = (
            self.write_word(slot, 0, box),
            self.write_word(slot, 1, offset),
            self.write_word(slot, 2, count),
        )
        return writes, slot

    def reinterpret(
        self,
        slots: Slots,
        source: types.Type,
        target: types.Type,
        ir: lir.Expr,
    ) -> lir.Expr:
        """The bytes of a value as a value of another type of the same size.
        A value in memory is cast where it is: nothing is mutated, so it and
        the cast can share their bytes."""
        if self.context.is_zero_size(source):
            return lir.Seq(ir, lir.Nothing())
        was, now = self.scalar_type(source), self.scalar_type(target)
        if was is None and now is None:
            return ir
        if was is None:
            return self.load_value(target, ir)
        if now is None:
            slot = slots.take(self.context.layout(target))
            return lir.Seq(self.store_value(source, slot, 0, ir), slot)
        assert isinstance(source, types.PrimitiveType)
        assert isinstance(target, types.PrimitiveType)
        template = builtins.reinterpret(source.name, target.name, self.pointer.valtype)
        return lir.Builtin(template, (ir,), now)

    #
    # Counting owners
    #

    def keep(self, type_: types.Type, value: lir.Expr) -> lir.Expr:
        """Count one more owner of each block a value holds."""
        return self.each_block("keep", type_, value)

    def drop(self, type_: types.Type, value: lir.Expr) -> lir.Expr:
        """Let go of each block a value holds."""
        return self.each_block("drop", type_, value)

    def free_kept_block(self, kept: Reusable) -> lir.Expr:
        """Free a block kept for reuse that no box takes. Its local holds
        zero when the box had other owners."""
        size = lir.Const(self.pointer, kept.size)
        freed = lir.Call("@free", (kept.place, size), lir.Empty())
        return lir.If(self.compare("ne", kept.place, 0), freed, lir.Nothing())

    def each_block(self, verb: Verb, type_: types.Type, value: lir.Expr) -> lir.Expr:
        """Keep or drop each block a value holds: a block it holds alone at
        once, and the blocks inside a struct, a record, an enum or an array
        by a function generated for its type."""
        if not self.context.holds_block(type_):
            return lir.Nothing()
        sole = self.sole_block(type_, value)
        if sole is None:
            walk = self.blocks_function(verb, type_)
            return lir.Call(walk, (value,), lir.Empty())
        release, block = sole
        return lir.Call("@retain" if verb == "keep" else release, (block,), lir.Empty())

    def sole_block(
        self,
        type_: types.Type,
        value: lir.Expr,
    ) -> tuple[str, lir.Expr] | None:
        """For a value that holds one block alone (a box, a span, a text, a
        closure): the function that releases the block, and the block."""
        box = self.pointer_box(type_)
        if box is not None:
            return self.release_box_function(box.element), value
        match type_:
            case types.SpanType(element=element):
                return self.release_array_function(element), self.read_word(value, 0)
            case types.PrimitiveType(name="string"):
                release = self.release_array_function(types.UINT8)
                return release, self.read_word(value, 0)
            case types.FnType():
                return RELEASE_ENV, self.read_word(value, 1)
            case _:
                return None

    def blocks_function(self, verb: Verb, type_: types.Type) -> str:
        """The function that keeps or drops every block inside a struct, a
        record, an enum or an array at an address. The last is a tail call,
        so a chain unwinds in constant stack."""
        name = f"@{verb} {types.describe(type_, qualified=True)}"
        at = lir.Local("at", self.pointer)
        return self.define_once(name, (at,), lambda: self.blocks_body(verb, type_, at))

    def define_once(
        self,
        name: str,
        taken: tuple[lir.Local, ...],
        body: Callable[[], lir.Expr],
    ) -> str:
        """Define a function the compiler writes, unless it is there. It is
        named now and its body made later: a type may reach itself, or ever
        larger types, through an array or a box."""
        if name not in self.functions:
            self.generated += 1
            if self.generated > SPECIALIZATION_LIMIT:
                raise UserError(
                    self.elaborated.main.node.loc,
                    "specialization-limit",
                    f"more than {SPECIALIZATION_LIMIT} functions to keep and drop"
                    " blocks; does a type hold a box of a type that grows?",
                )
            self.functions[name] = lir.Function(name, taken, lir.Empty(), lir.Nothing())
            self.generating.append((name, body))
        return name

    def blocks_body(self, verb: Verb, type_: types.Type, at: lir.Local) -> lir.Expr:
        match type_:
            case types.ArrayType(element=element):
                each = self.each_function(verb, element)
                count = lir.Const(self.pointer, type_.count)
                return lir.Call(each, (at, count), lir.Empty())
            case types.EnumType():
                return self.by_tag(
                    type_,
                    at,
                    lambda parts: self.each_part(verb, at, parts),
                    lir.Nothing(),
                )
            case _:
                fields = tuple(f.type for f in self.context.fields(type_))
                return self.each_part(verb, at, self.parts_holding_blocks(fields, 0))

    def each_part(self, verb: Verb, at: lir.Expr, parts: Parts) -> lir.Expr:
        return effects_in_turn(
            tuple(
                self.each_block(verb, type_, self.load_value(type_, at, offset))
                for type_, offset in parts
            )
        )

    def parts_holding_blocks(
        self,
        sequence: tuple[types.Type, ...],
        start: int,
    ) -> Parts:
        """Which of some values stored one after another from `start` hold
        blocks, and where each is."""
        offsets, _ = self.context.layout_in_sequence(sequence)
        return tuple(
            (type_, start + offset)
            for type_, offset in zip(sequence, offsets, strict=True)
            if self.context.holds_block(type_)
        )

    def by_tag(
        self,
        enum: types.EnumType,
        at: lir.Expr,
        per_case: Callable[[Parts], lir.Expr],
        otherwise: lir.Expr,
    ) -> lir.Expr:
        """Test an enum's tag for each case whose fields hold blocks, and do
        what `per_case` makes of those fields there, and `otherwise` for the
        rest."""
        payload = self.context.payload_offset(enum)
        body = otherwise
        for tag, (_, fields) in reversed(tuple(enumerate(self.context.cases(enum)))):
            parts = self.parts_holding_blocks(tuple(f.type for f in fields), payload)
            if parts:
                body = lir.If(tag_equals(at, tag), per_case(parts), body)
        return body

    def each_function(self, verb: Verb, element: types.Type) -> str:
        """The function that keeps or drops the blocks of `count` values in
        a row, starting at an address: a loop, written as a tail call."""
        name = f"@{verb} each {types.describe(element, qualified=True)}"
        at, count = lir.Local("at", self.pointer), lir.Local("count", self.pointer)

        def body() -> lir.Expr:
            stride = self.context.layout(element).stride
            rest = (
                self.arithmetic("add", at, stride),
                self.arithmetic("sub", count, 1),
            )
            again = lir.Call(name, rest, lir.Empty())
            done = self.compare("eq", count, 0)
            each = self.each_block(verb, element, self.load_value(element, at))
            return lir.If(done, lir.Nothing(), lir.Seq(each, again))

        return self.define_once(name, (at, count), body)

    def release_box_function(self, element: types.Type) -> str:
        """The function that gives up one owner of a box of a type. When none
        is left it drops what the box held and frees the box."""
        if isinstance(element, types.ArrayType):
            return self.release_array_function(element.element)
        name = f"@release &{types.describe(element, qualified=True)}"
        box = lir.Local("box", self.pointer)

        def body() -> lir.Expr:
            size = lir.Const(self.pointer, self.box_bytes(element))
            freed = lir.Call("@free", (box, size), lir.Empty())
            held = self.offset_address(box, self.box_header_bytes(element))
            return self.if_last_owner(box, (self.released_then(element, held, freed),))

        return self.define_once(name, (box,), body)

    def released_then(
        self,
        type_: types.Type,
        at: lir.Expr,
        freed: lir.Expr,
    ) -> lir.Expr:
        """Drop what a value at an address holds, then free the block it is
        in. Nothing is read out of a freed block, and the last release is
        still the last thing done, so that a long chain is let go of in
        constant stack: the last block the value holds is read out first,
        the block is freed, and that one is released after."""
        if not self.context.holds_block(type_):
            return freed
        sole = self.sole_block(type_, self.load_value(type_, at))
        if sole is not None:
            release, block = sole
            last = lir.Local("last", self.pointer)
            released = lir.Call(release, (last,), lir.Empty())
            return lir.Let(last.name, block, lir.Seq(freed, released))
        match type_:
            case types.EnumType():
                return self.by_tag(
                    type_,
                    at,
                    lambda parts: self.parts_released_then(at, parts, freed),
                    freed,
                )
            case types.StructType() | types.RecordType():
                fields = tuple(f.type for f in self.context.fields(type_))
                parts = self.parts_holding_blocks(fields, 0)
                return self.parts_released_then(at, parts, freed)
            case _:
                return lir.Seq(self.drop(type_, at), freed)

    def parts_released_then(
        self,
        at: lir.Expr,
        parts: Parts,
        freed: lir.Expr,
    ) -> lir.Expr:
        """Drop each part of a value at an address, then free the block it
        is in, as `released_then` does with the last part."""
        if not parts:
            return freed
        *earlier, (last, offset) = parts
        dropped = tuple(self.drop(t, self.load_value(t, at, o)) for t, o in earlier)
        released = self.released_then(last, self.offset_address(at, offset), freed)
        return effects_in_turn((*dropped, released))

    def if_last_owner(self, box: lir.Local, effects: tuple[lir.Expr, ...]) -> lir.Expr:
        last = lir.Call("@last", (box,), I32)
        return lir.If(last, effects_in_turn(effects), lir.Nothing())

    def release_array_function(self, element: types.Type) -> str:
        """The function that gives up one owner of a boxed array, which a
        `&Arr(T, n)` and every span of it share. Its length is in the block."""
        name = f"@release Span<{types.describe(element, qualified=True)}>"
        box = lir.Local("box", self.pointer)

        def body() -> lir.Expr:
            length = self.read_word(box, 1)
            size = self.boxed_array_bytes(element, length)
            freed = lir.Call("@free", (box, size), lir.Empty())
            if not self.context.holds_block(element):
                return self.if_last_owner(box, (freed,))
            each = self.each_function("drop", element)
            held = lir.Call(each, (self.array_elements(box), length), lir.Empty())
            return self.if_last_owner(box, (held, freed))

        return self.define_once(name, (box,), body)

    #
    # Representations
    #

    def ir_type(self, type_: types.Type) -> lir.Type:
        """What stands for a value of the type in Wasm: nothing for a type of
        size zero, a scalar for itself, and for a memory value its address."""
        if self.context.is_zero_size(type_):
            return lir.Empty()
        return self.scalar_type(type_) or self.pointer

    def scalar_type(self, type_: types.Type) -> lir.Scalar | None:
        if self.pointer_box(type_) is not None:
            return self.pointer
        match type_:
            case types.PrimitiveType(name="string" | "unit"):
                return None
            case types.PrimitiveType(name=name):
                return lir.Scalar(builtins.valtype(name, self.pointer.valtype))
            case _:
                return None

    def pointer_box(self, type_: types.Type) -> types.BoxType | None:
        """The box a value of the type is the pointer of: a box itself, or an
        enum that is a box's pointer or zero."""
        if isinstance(type_, types.BoxType):
            return type_
        nullable = self.context.nullable_box(type_)
        return None if nullable is None else nullable[0]

    def in_memory(self, type_: types.Type) -> bool:
        return not self.context.is_zero_size(type_) and self.scalar_type(type_) is None

    def offset_address(self, address: lir.Expr, offset: int) -> lir.Expr:
        if offset == 0:
            return address
        if isinstance(address, lir.Frame):
            return lir.Frame(address.offset + offset, address.type)
        return self.arithmetic("add", address, offset)

    def load_value(
        self,
        type_: types.Type,
        address: lir.Expr,
        offset: int = 0,
    ) -> lir.Expr:
        """The value of a type that is at an address: a scalar is read, a
        memory value is its address, and one of size zero is nothing."""
        if self.context.is_zero_size(type_):
            return lir.Seq(address, lir.Nothing())
        scalar = self.scalar_type(type_)
        if scalar is None:
            return self.offset_address(address, offset)
        bits, signed = self.memory_width(type_)
        return lir.Load(scalar, address, offset, bits, signed)

    def store_value(
        self,
        type_: types.Type,
        address: lir.Expr,
        offset: int,
        value: lir.Expr,
    ) -> lir.Expr:
        """Put a value of a type at an address: a scalar is written, a memory
        value is copied, and one of size zero is only evaluated."""
        if self.context.is_zero_size(type_):
            return value
        if self.scalar_type(type_) is None:
            return lir.Copy(
                self.offset_address(address, offset),
                value,
                self.context.layout(type_).size,
            )
        return lir.Store(address, offset, value, self.memory_width(type_)[0])

    def memory_width(self, type_: types.Type) -> tuple[lir.Width, bool]:
        if self.pointer_box(type_) is not None or type_ == types.USIZE:
            return self.word_width, False
        assert isinstance(type_, types.PrimitiveType)
        bits = builtins.BITS[type_.name]
        assert bits != 0
        return bits, type_.name in builtins.SIGNED

    def box_header_bytes(self, type_: types.Type) -> int:
        """How many bytes of a box come before the value it holds: its count,
        and for an array its length, which a span of it will need."""
        if isinstance(type_, types.ArrayType):
            return self.boxed_array_header
        return lir.round_up(self.word, self.context.layout(type_).align)

    def box_bytes(self, element: types.Type) -> int:
        """The size of a box's block, which its allocation, its free and its
        reuse all state."""
        return self.box_header_bytes(element) + self.context.layout(element).size

    @property
    def word_width(self) -> lir.Width:
        return 64 if self.word == 8 else 32

    def read_word(self, address: lir.Expr, index: int) -> lir.Expr:
        return lir.Load(self.pointer, address, index * self.word, self.word_width)

    def write_word(
        self,
        address: lir.Expr,
        index: int,
        value: lir.Expr | int,
    ) -> lir.Expr:
        if isinstance(value, int):
            value = lir.Const(self.pointer, value)
        return lir.Store(address, index * self.word, value, self.word_width)

    def arithmetic(self, op: str, left: lir.Expr, right: lir.Expr | int) -> lir.Expr:
        """`add`, `sub` or `mul` of two addresses or counts."""
        p = self.pointer.valtype
        operand = lir.Const(self.pointer, right) if isinstance(right, int) else right
        return lir.Builtin(f"({p}.{op} {{0}} {{1}})", (left, operand), self.pointer)

    def compare(self, op: str, left: lir.Expr, right: lir.Expr | int) -> lir.Expr:
        """A comparison of two addresses or counts, such as `eq` or `ge_u`."""
        p = self.pointer.valtype
        operand = lir.Const(self.pointer, right) if isinstance(right, int) else right
        return lir.Builtin(f"({p}.{op} {{0}} {{1}})", (left, operand), I32)

    @property
    def boxed_array_header(self) -> int:
        """A boxed array starts with its count and its length. No element is
        aligned past two words, so the elements follow at once."""
        return 2 * self.word

    def boxed_array_bytes(self, element: types.Type, length: lir.Expr) -> lir.Expr:
        """The size of a boxed array's block: its header, then the elements."""
        elements = self.arithmetic("mul", length, self.context.layout(element).stride)
        return self.arithmetic("add", elements, self.boxed_array_header)

    def new_boxed_array(
        self,
        box: lir.Local,
        length: lir.Expr | int,
    ) -> tuple[lir.Expr, lir.Expr]:
        """A new boxed array starts with a count of one owner, then its length."""
        return self.write_word(box, 0, 1), self.write_word(box, 1, length)

    def array_elements(self, box: lir.Expr) -> lir.Expr:
        """Where a boxed array's elements start."""
        return self.offset_address(box, self.boxed_array_header)

    def array_element(
        self,
        box: lir.Expr,
        index: lir.Expr,
        stride: int,
    ) -> lir.Expr:
        offset = self.arithmetic("mul", index, stride)
        return self.arithmetic("add", self.array_elements(box), offset)

    #
    # The module's data
    #

    def constant_value(self, declared: types.ConstDecl) -> Typed:
        """A const's value, a literal of a Pod type: a number is the number,
        and a value in memory is the address of its bytes in the module's
        data, put there once."""
        if declared not in self.constants:
            value = self.elaborated.constants[declared.node]
            self.constants[declared] = Typed(self.constant_in_place(value), value.type)
        return self.constants[declared]

    def constant_in_place(self, value: mir.Expr) -> lir.Expr:
        type_ = value.type
        if self.context.is_zero_size(type_):
            return lir.Nothing()
        if self.in_memory(type_):
            align = self.context.layout(type_).align
            return lir.Const(
                self.pointer, self.static_data(self.literal_bytes(value, type_), align)
            )
        match value:
            case mir.Literal(value=int() | float() as number):
                return self.number_literal(number, type_)
            case _:
                raise AssertionError(f"not a literal of {types.describe(type_)}")

    def number_literal(self, value: int | float, type_: types.Type) -> lir.Const:
        assert isinstance(type_, types.PrimitiveType)
        valtype = builtins.valtype(type_.name, self.pointer.valtype)
        return lir.Const(lir.Scalar(valtype), value)

    def literal_bytes(self, node: mir.Expr, type_: types.Type) -> bytes:
        """The bytes of a literal of a Pod type. No byte of a Pod value is
        padding, so its parts' bytes in order are its own."""
        match type_, node:
            case types.PrimitiveType(name=name), mir.Literal(
                value=int() | float() as value
            ):
                size = self.context.layout(type_).size
                if name in builtins.FLOATS:
                    return struct.pack("<f" if size == 4 else "<d", value)
                assert isinstance(value, int)
                return (value % (1 << 8 * size)).to_bytes(size, "little")
            case types.ArrayType(element=element), mir.Array(elements=elements):
                return b"".join(self.literal_bytes(e, element) for e in elements)
            case types.RecordType(fields=fields), mir.Record(
                chosen=chosen, values=values
            ):
                written = dict(zip(chosen, values, strict=True))
                return b"".join(
                    self.literal_bytes(written[index], f.type)
                    for index, f in enumerate(fields)
                )
            case _:
                raise AssertionError(f"not a literal of {types.describe(type_)}")

    def text_literal(self, content: bytes) -> lir.Expr:
        """A text literal: in the module's data, a boxed array of its bytes,
        then a span over it. The array's count of -1 says it is never freed.
        Equal literals are one."""
        if content not in self.texts:
            word = self.word
            box = lir.round_up(self.data_end, word)
            padding = bytes(-len(content) % word)
            array = self.word_bytes(-1, len(content)) + content + padding
            span = self.word_bytes(box, 0, len(content))
            self.static_data(array + span, word)
            self.texts[content] = box + len(array)
        return lir.Const(self.pointer, self.texts[content])

    def static_case_box(self, enum: types.EnumType, tag: int) -> int:
        """A counted case with no fields: one block in the module's data,
        which is never counted or freed."""
        layout = self.context.layout(enum)
        count = self.word_bytes(-1).ljust(self.box_header_bytes(enum), b"\0")
        tagged = tag.to_bytes(TAG_BYTES, "little").ljust(layout.size, b"\0")
        return self.static_block(count + tagged, layout.align)

    def static_block(self, content: bytes, align: int) -> int:
        """Bytes in the module's data, put there once however often asked."""
        if content not in self.blocks:
            self.blocks[content] = self.static_data(content, max(align, self.word))
        return self.blocks[content]

    @property
    def data_end(self) -> int:
        return lir.data_end(self.statics)

    def static_data(self, content: bytes, align: int) -> int:
        address = lir.round_up(self.data_end, align)
        self.statics.append(lir.Data(address, content))
        return address

    def word_bytes(self, *values: int) -> bytes:
        return b"".join(v.to_bytes(self.word, "little", signed=v < 0) for v in values)

    def table_index(self, function: str) -> lir.Expr:
        index = self.table.setdefault(function, len(self.table))
        return lir.FunctionIndex(function, index)


@dataclass(frozen=True)
class Specialization:
    """A method at its own type arguments, and at one way of being passed
    its arguments: `lent` says, parameter by parameter with `self` first,
    which the caller keeps. `function` is the method elaborated for that
    way."""

    function: mir.Function
    method: Method
    arguments: tuple[types.Type, ...]
    lent: tuple[bool, ...] = ()
    # Whether it writes its answer at an address it is given last, so that a
    # call whose answer fills a field of a new box is the caller's last.
    into: bool = False

    @property
    def name(self) -> str:
        spelled = ", ".join(types.describe(a, qualified=True) for a in self.arguments)
        modes = "".join("l" if lent else "t" for lent in self.lent)
        typed = self.method.name + (f"<{spelled}>" if self.arguments else "")
        passed = typed + (f" lent {modes}" if modes else "")
        return passed + (" into" if self.into else "")


#
# Functions and their frames
#


@dataclass(frozen=True)
class FunctionEnd:
    """End a function: hand over its result, which the body gave up for its
    caller to own.

    A memory result is copied to where the caller asked. A call in tail
    position is handed this function's `out`, so it stays a tail call. A
    closure's code releases its environment last, or before such a call,
    whose arguments are computed first. A tail call gives up the frame, so
    what it passes is worked out before it, out of the frame's reach.
    """

    program: Program
    result: types.Type
    slots: Slots
    # Set where the answer is written at an address the caller gives.
    into: bool = False
    # Set in a closure's code, which releases its environment as it ends.
    closure: bool = False

    @property
    def cleanup(self) -> tuple[lir.Expr, ...]:
        if not self.closure:
            return ()
        env = lir.Local(ENV, self.program.pointer)
        return (lir.Call(RELEASE_ENV, (env,), lir.Empty()),)

    def end(self, value: lir.Expr) -> lir.Expr:
        memory = self.program.in_memory(self.result)
        match value:
            case lir.Let(name=name, value=bound, body=lir.Local(name=answer)) if (
                answer == name
            ):
                # A value bound only to be the result is the result: the call
                # that makes it can be the last thing done.
                return self.end(bound)
            case lir.Let(name=name, value=bound, body=body):
                return lir.Let(name, bound, self.end(body))
            case lir.Seq(first=lir.Store() as store, then=lir.Local() as box) if (
                filled := self.field_filled(store, box)
            ):
                return filled
            case lir.Seq(first=first, then=then):
                return lir.Seq(first, self.end(then))
            case lir.If(condition=condition, then=then, otherwise=otherwise):
                return lir.If(condition, self.end(then), self.end(otherwise))
            case lir.Call() if self.into and self.can_write(value):
                into = lir.Local(INTO, self.program.pointer)
                return self.tail_call(self.call_into(value, into))
            case lir.Call() | lir.CallIndirect() if (
                value.into is not None
            ) == memory and not self.into:
                return self.tail_call(value)
            case lir.Unreachable():
                empty = memory or self.into
                return lir.Unreachable(lir.Empty() if empty else value.type)
            case _:
                return self.answer(value)

    def field_filled(self, store: lir.Store, box: lir.Local) -> lir.Expr | None:
        """A new box as the answer, when the last thing it is filled with is
        a call that can write its answer into the field itself. In a function
        that writes its answer, that call is then its last."""
        call = self.call_filling(store, box)
        if call is None:
            return None
        field_at = self.program.offset_address(box, store.offset)
        filled = self.call_into(call, field_at)
        if self.into:
            return lir.Seq(self.answer(box), self.tail_call(filled))
        return lir.Seq(filled, self.answer(box))

    def call_filling(self, store: lir.Store, box: lir.Local) -> lir.Call | None:
        """The call whose answer a store of a box's field writes, when the
        call can write it there itself."""
        if store.address != box or self.closure:
            return None
        value = store.value
        if isinstance(value, lir.Call) and self.can_write(value):
            return value
        return None

    def can_write(self, call: lir.Call) -> bool:
        """Whether a call's function could write its answer where it is told."""
        specialization = self.program.requested.get(call.function)
        if specialization is None or call.into is not None:
            return False
        return specialization.method.node.body is not None

    def call_into(self, call: lir.Call, address: lir.Expr) -> lir.Call:
        specialization = replace(self.program.requested[call.function], into=True)
        self.program.request_specialization(specialization)
        arguments = (*call.arguments, address)
        return replace(
            call, function=specialization.name, arguments=arguments, type=lir.Empty()
        )

    def answer(self, value: lir.Expr) -> lir.Expr:
        program, cleanup = self.program, self.cleanup
        if self.into:
            width, _ = program.memory_width(self.result)
            into = lir.Local(INTO, program.pointer)
            handed = lir.Store(into, 0, value, width)
            return effects_then_value((handed, *cleanup), lir.Nothing())
        if program.in_memory(self.result):
            out = lir.Local(OUT, program.pointer)
            handed = lir.Copy(out, value, program.context.layout(self.result).size)
            return effects_then_value((handed, *cleanup), lir.Nothing())
        if isinstance(value.type, lir.Empty):
            return effects_then_value((value, *cleanup), lir.Nothing())
        if not cleanup:
            return value
        answer = self.slots.local(value.type)
        return lir.Let(answer.name, value, effects_then_value(cleanup, answer))

    def tail_call(self, call: lir.Call | lir.CallIndirect) -> lir.Expr:
        """The last call. In a function with a frame or a cleanup, its
        operands are bound first, then the cleanup runs, then each memory
        argument that would not outlive the frame is moved into its room."""
        program, cleanup = self.program, self.cleanup
        if program.in_memory(self.result):
            arguments = (*call.arguments, lir.Local(OUT, program.pointer))
            call = replace(call, arguments=arguments, type=lir.Empty(), into=None)
        framed = self.slots.size > 0
        if not cleanup and not framed:
            return call
        bound: list[tuple[lir.Local, lir.Expr]] = []
        arguments = tuple(self.bound_first(a, bound) for a in call.arguments)
        if isinstance(call, lir.CallIndirect):
            call = replace(call, index=self.bound_first(call.index, bound))
        homes = call.homes if framed else ()
        moves, passed = self.moved_to_rooms(homes, arguments)
        made = effects_then_value((*cleanup, *moves), replace(call, arguments=passed))
        return let_each(tuple(bound), made)

    def bound_first(
        self,
        value: lir.Expr,
        bound: list[tuple[lir.Local, lir.Expr]],
    ) -> lir.Expr:
        """An operand of a tail call, worked out before anything else is
        done: a local it is bound to, in `bound`, unless nothing could
        change it."""
        if isinstance(value, lir.Local | lir.Const | lir.Frame | lir.Nothing):
            return value
        local = self.slots.local(value.type)
        bound.append((local, value))
        return local

    def moved_to_rooms(
        self,
        homes: tuple[lir.Home, ...],
        arguments: tuple[lir.Expr, ...],
    ) -> tuple[tuple[lir.Expr, ...], tuple[lir.Expr, ...]]:
        """Move each memory argument of a tail call into the room the
        callee's frame keeps for it, unless it is already there: the copies,
        and the arguments as they are then passed.

        Each is first copied aside, past the frame's own slots, and then down
        into its room, the lowest first. The asides are as far apart as the
        rooms, so none is overwritten before it is read."""
        moving = tuple(h for h in homes if not h.kept)
        if not moving:
            return (), arguments
        pointer = self.program.pointer
        start = self.slots.aside(max(h.offset + h.size for h in moving))
        rooms = {h.argument: lir.Frame(h.offset, pointer) for h in moving}
        aside = {h.argument: lir.Frame(start + h.offset, pointer) for h in moving}
        out = tuple(
            lir.Copy(aside[h.argument], arguments[h.argument], h.size) for h in moving
        )
        down = tuple(
            lir.Copy(rooms[h.argument], aside[h.argument], h.size) for h in moving
        )
        passed = tuple(rooms.get(i, a) for i, a in enumerate(arguments))
        return (*out, *down), passed


@dataclass(frozen=True)
class TextJoin:
    """The code that joins texts into one. Everything is copied once, into
    one new boxed array: each literal from the module's data, where they are
    stored end to end from `data`, and each value from its own bytes."""

    program: Program
    literals: tuple[bytes, ...]
    data: int
    site: str

    @property
    def total(self) -> lir.Local:
        return lir.Local(self.site + ".length", self.program.pointer)

    def value(self, index: int) -> lir.Local:
        return lir.Local(f"{self.site}.{index}", self.program.pointer)

    def start(self, index: int) -> lir.Local:
        """Where a value goes: after the literal before it."""
        return lir.Local(f"{self.site}.at{index}", self.program.pointer)

    def length(self, index: int) -> lir.Expr:
        return self.program.read_word(self.value(index), 2)

    def end(self, index: int) -> lir.Expr:
        """Where the literal after a value ends."""
        add = self.program.arithmetic
        after = len(self.literals[index + 1])
        return add("add", add("add", self.start(index), self.length(index)), after)

    def bindings(
        self,
        values: tuple[lir.Expr, ...],
    ) -> tuple[tuple[lir.Local, lir.Expr], ...]:
        """Each value, then where each goes, then the length of the whole."""
        first = lir.Const(self.program.pointer, len(self.literals[0]))
        held = tuple((self.value(i), value) for i, value in enumerate(values))
        starts = tuple(
            (self.start(i), first if i == 0 else self.end(i - 1))
            for i in range(len(values))
        )
        return (*held, *starts, (self.total, self.end(len(values) - 1)))

    def copies(self, box: lir.Local) -> tuple[lir.Expr, ...]:
        program = self.program
        bytes_ = program.array_elements(box)
        first = self.copy_literal(0, bytes_, lir.Const(program.pointer, 0))
        values = range(len(self.literals) - 1)
        rest = (self.copy_value(index, bytes_) for index in values)
        return first + tuple(copy for copies in rest for copy in copies)

    def copy_literal(
        self,
        index: int,
        bytes_: lir.Expr,
        to: lir.Expr,
    ) -> tuple[lir.Expr, ...]:
        program = self.program
        start = self.data + sum(map(len, self.literals[:index]))
        length = len(self.literals[index])
        target = program.arithmetic("add", bytes_, to)
        copy = lir.Copy(target, lir.Const(program.pointer, start), length)
        return (copy,) if length else ()

    def copy_value(self, index: int, bytes_: lir.Expr) -> tuple[lir.Expr, ...]:
        """A value's bytes, then the literal after it."""
        program = self.program
        start, length = self.start(index), self.length(index)
        source = program.span_bytes_address(self.value(index))
        copy = lir.Copy(program.arithmetic("add", bytes_, start), source, length)
        end = program.arithmetic("add", start, length)
        return (copy, *self.copy_literal(index + 1, bytes_, end))


@dataclass(frozen=True)
class Typed:
    """A lowered expression and the source type it has.

    For a memory value the expression is its address: where the bytes are.
    """

    ir: lir.Expr
    type: types.Type


@dataclass(eq=False)
class Reusable:
    """A block whose one owner let go of it where a box was taken apart, kept
    for a box of its size that the code after makes. `place` is a local that
    holds the block, or zero when the box had other owners.

    `taken` says whether a box took it on the path being lowered. Branches
    agree on that once lowered: a branch that leaves it while the other takes
    it frees it on entry."""

    place: lir.Local
    size: int
    taken: bool = False


@dataclass
class Slots:
    """The stack memory one call keeps: room for each memory parameter, which
    only a tail call moves there, then a slot for each memory value its body
    makes, then the place a tail call puts aside what it moves. A slot is
    never reused, so an address in the frame stays good for the call."""

    pointer: lir.Scalar
    size: int = 0
    made: int = 0
    # Each memory parameter, by its name: where the frame keeps room for it,
    # and its type.
    given: dict[str, tuple[int, types.Type]] = field(
        default_factory=lambda: dict[str, tuple[int, types.Type]]()
    )
    # Where a tail call puts aside what it moves, once one does.
    set_aside: int | None = None

    def take(self, layout: Layout) -> lir.Frame:
        offset = lir.round_up(self.size, layout.align)
        self.size = offset + layout.size
        return lir.Frame(offset, self.pointer)

    def aside(self, size: int) -> int:
        """Where a tail call puts aside `size` bytes it moves: past every
        slot of the body, at an offset every alignment divides. Each tail
        call of the function puts them in the same place, since one runs."""
        if self.set_aside is None:
            self.set_aside = lir.round_up(self.size, FRAME_ALIGN)
        self.size = max(self.size, self.set_aside + size)
        return self.set_aside

    def local(self, type_: lir.Type) -> lir.Local:
        """A local of the lowering's own, which no name of the body is."""
        self.made += 1
        return lir.Local(f"{OWN}{self.made}", type_)

    @property
    def frame(self) -> int:
        return lir.round_up(self.size, FRAME_ALIGN)


#
# Expressions
#


@dataclass(frozen=True)
class Body:
    """The walk of one body at its type arguments. It visits the parts of
    each expression, then hands what they came to to the lowerer."""

    lowerer: Lowerer
    arguments: Mapping[str, types.Type]

    def expr(self, node: mir.Expr) -> Typed:
        lowerer = self.lowerer
        match node:
            case mir.Literal(value=value):
                return lowerer.visit_literal(value, self.type_of(node))
            case mir.Local(name=name):
                return lowerer.places[name]
            case mir.Capture(index=index):
                return lowerer.captures[index]
            case mir.ConstParameter(name=name):
                return lowerer.visit_const_parameter(self.arguments[name])
            case mir.Constant(declaration=declaration):
                return lowerer.program.constant_value(declaration)
            case mir.Let(name=name, value=value, body=body):
                held = self.expr(value)
                lowerer.bind(name, held.type)
                return lowerer.visit_let(name, held, self.expr(body))
            case mir.Seq(first=first, then=then):
                return lowerer.visit_seq(self.expr(first), self.expr(then))
            case mir.If():
                return self.if_expr(node)
            case mir.Unreachable():
                return lowerer.visit_unreachable(self.type_of(node))
            case mir.Own(name=name, value=value):
                return lowerer.visit_own(name, self.expr(value))
            case mir.Dup(value=value):
                return lowerer.visit_dup(self.expr(value), isinstance(value, mir.Local))
            case mir.Drop(name=name):
                return lowerer.visit_drop(lowerer.places[name])
            case mir.Take(subject=subject, tag=tag, names=names, body=body):
                apart = lowerer.take_apart(lowerer.places[subject], tag, names)
                return lowerer.visit_take(apart, self.expr(body))
            case mir.Box():
                return self.box_expr(node)
            case mir.Deref(operand=operand):
                return lowerer.unbox(self.expr(operand))
            case mir.Operation(operands=operands):
                type_ = self.type_of(node)
                return lowerer.visit_operation(node, type_, self.exprs(operands))
            case mir.Array(elements=elements):
                type_ = self.type_of(node)
                assert isinstance(type_, types.ArrayType)
                return lowerer.visit_array_expr(type_, self.all_stored(elements))
            case mir.Record(chosen=chosen, values=values):
                type_ = self.type_of(node)
                assert isinstance(type_, types.StructType | types.RecordType)
                return lowerer.build_fields(type_, chosen, self.all_stored(values))
            case mir.Case(values=values):
                stored = self.all_stored(values)
                return lowerer.visit_case_expr(node, self.type_of(node), stored)
            case mir.Field(receiver=receiver, index=index, tag=tag):
                return lowerer.read_fields(self.expr(receiver), tag)[index]
            case mir.IsCase(value=value, tag=tag):
                return lowerer.visit_is_case(self.expr(value), tag)
            case mir.Index(receiver=receiver, index=index):
                indexed, at = self.expr(receiver), self.expr(index)
                return lowerer.visit_index_expr(node, self.type_of(node), indexed, at)
            case mir.Lambda():
                return self.lambda_expr(node)
            case mir.Call(callee=callee, arguments=arguments):
                closure, given = self.stored(callee), self.exprs(arguments)
                return lowerer.visit_call_expr(node, self.type_of(node), closure, given)
            case mir.MethodCall():
                return self.method_call(node)
            case mir.Join(texts=texts):
                return lowerer.visit_join(node, self.exprs(texts))
            case _:
                raise NotImplementedError()

    def exprs(self, nodes: tuple[mir.Expr, ...]) -> tuple[Typed, ...]:
        return tuple(map(self.expr, nodes))

    def stored(self, node: mir.Expr) -> Typed:
        """An operand that a new value stores at once: a copy of it reads
        the bytes where they are."""
        if isinstance(node, mir.Dup):
            return self.lowerer.counted(self.expr(node.value))
        return self.expr(node)

    def all_stored(self, nodes: tuple[mir.Expr, ...]) -> tuple[Typed, ...]:
        return tuple(map(self.stored, nodes))

    def box_expr(self, node: mir.Box) -> Typed:
        """`&E.C { .. }` and `&S { .. }` are built where their box keeps them."""
        lowerer, type_, operand = self.lowerer, self.type_of(node), node.operand
        assert isinstance(type_, types.BoxType)
        match operand:
            case mir.Case(values=values):
                stored = self.all_stored(values)
                return lowerer.visit_boxed_case_expr(type_, operand, stored)
            case mir.Record(chosen=chosen, values=values) if isinstance(
                type_.element, types.StructType
            ):
                return lowerer.visit_boxed_fields(
                    type_, type_.element, chosen, self.all_stored(values)
                )
            case _:
                return lowerer.visit_box_expr(type_, self.stored(operand))

    def if_expr(self, node: mir.If) -> Typed:
        lowerer = self.lowerer
        condition = self.expr(node.condition)
        offered = lowerer.blocks_offered()
        consequence = self.expr(node.consequence)
        first = lowerer.blocks_taken(offered)
        alternative = self.expr(node.alternative)
        second = lowerer.blocks_taken(offered)
        frees = lowerer.join_kept(offered, first, second)
        branches = (consequence, alternative)
        return lowerer.visit_if(self.type_of(node), condition, branches, frees)

    def lambda_expr(self, node: mir.Lambda) -> Typed:
        lowerer, type_ = self.lowerer, self.type_of(node)
        assert isinstance(type_, types.FnType)
        captures = self.all_stored(node.captures)
        parameters = tuple((p.name, self.instantiate(p.type)) for p in node.parameters)
        closure = lowerer.begin_closure(node, parameters, captures)
        body = Body(closure.lowerer, self.arguments).expr(node.body)
        return lowerer.visit_lambda_expr(node, type_, closure, captures, body)

    def method_call(self, node: mir.MethodCall) -> Typed:
        lowerer, callee, result = self.lowerer, node.method, self.type_of(node)
        given = self.exprs(node.arguments)
        if isinstance(callee, Builtin):
            builtin = self.builtin(callee, node.loc)
            return lowerer.visit_builtin_call(node, builtin, result, given)
        method = self.method(callee, node.loc)
        type_arguments = tuple(map(self.instantiate, node.type_arguments))
        return lowerer.visit_method_call(node, method, type_arguments, result, given)

    #
    # Types
    #

    def instantiate(self, type_: types.Type) -> types.Type:
        return types.instantiate(type_, self.arguments)

    def type_of(self, node: mir.Expr) -> types.Type:
        return self.instantiate(node.type)

    def method(self, method: Method, loc: Loc) -> Method:
        return self.lowerer.context.instantiate_method(method, self.arguments, loc)

    def builtin(self, method: Builtin, loc: Loc) -> Builtin:
        """A cast between types that were not known is checked now that
        they are."""
        receiver = self.instantiate(method.receiver)
        result = self.instantiate(method.result)
        if method.name == "cast":
            return self.lowerer.context.cast(receiver, result, loc)
        params = tuple(map(self.instantiate, method.params))
        return replace(method, receiver=receiver, result=result, params=params)


@dataclass(frozen=True)
class Apart:
    """A value while it is taken apart: what binds each name to its field,
    what lets go of the rest, and the block kept of a box."""

    binds: tuple[tuple[lir.Local, lir.Expr], ...]
    effects: tuple[lir.Expr, ...]
    kept: Reusable | None = None


@dataclass(frozen=True)
class Closure:
    """A lambda while its body is lowered: its code's name and parameters,
    the body's lowerer, where its environment keeps each capture, and the
    environment's size."""

    name: str
    lowerer: Lowerer
    taken: tuple[lir.Local, ...]
    offsets: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class Lowerer:
    """Lower each expression of one body from its lowered parts. `function`
    names the function being lowered; its closures are named after it.

    The elaborated program says who owns each value. What is left to say is
    what owning is in memory. A name is a local, which holds a memory value's
    address. `Dup` counts one more owner of each block a value holds, and
    copies the value's bytes where they may not stay as they are; `Drop`
    counts one fewer. `Take` moves the parts out of a value, and keeps a
    box's block for the next box of its size: the reuse of Perceus.
    """

    program: Program
    function: str
    slots: Slots
    # What each name of the body reads.
    places: dict[str, Typed]
    # In a closure's code, what reads each value it captured.
    captures: tuple[Typed, ...] = ()
    # The blocks kept for reuse where the code being lowered runs, the newest
    # last.
    kept: list[Reusable] = field(default_factory=lambda: list[Reusable]())

    @property
    def context(self) -> Context:
        return self.program.context

    #
    # Literals, names and operators
    #

    def visit_literal(
        self,
        value: bool | int | float | str | None,
        type_: types.Type,
    ) -> Typed:
        program = self.program
        match value:
            case None:
                return Typed(lir.Nothing(), type_)
            case bool():
                return Typed(lir.Const(I32, int(value)), type_)
            case str():
                return Typed(program.text_literal(value.encode("utf-8")), type_)
            case _:
                return Typed(program.number_literal(value, type_), type_)

    def visit_const_parameter(self, length: types.Type) -> Typed:
        assert isinstance(length, types.LengthType)
        return Typed(lir.Const(self.program.pointer, length.value), types.USIZE)

    def bind(self, name: str, type_: types.Type) -> lir.Local:
        """The local a name of the body is: it is bound once, so it is good
        anywhere in the function from then on."""
        local = lir.Local(name, self.program.ir_type(type_))
        self.places[name] = Typed(local, type_)
        return local

    def visit_let(self, name: str, value: Typed, body: Typed) -> Typed:
        return Typed(lir.Let(name, value.ir, body.ir), body.type)

    def visit_seq(self, first: Typed, then: Typed) -> Typed:
        return Typed(lir.Seq(first.ir, then.ir), then.type)

    def visit_if(
        self,
        type_: types.Type,
        condition: Typed,
        branches: tuple[Typed, Typed],
        frees: tuple[tuple[lir.Expr, ...], tuple[lir.Expr, ...]],
    ) -> Typed:
        """`frees` is what each branch frees on entry."""
        then, otherwise = (
            effects_then_value(free, branch.ir)
            for free, branch in zip(frees, branches, strict=True)
        )
        return Typed(lir.If(condition.ir, then, otherwise), type_)

    def visit_unreachable(self, type_: types.Type) -> Typed:
        return Typed(lir.Unreachable(self.program.ir_type(type_)), type_)

    def visit_operation(
        self,
        node: mir.Operation,
        type_: types.Type,
        operands: tuple[Typed, ...],
    ) -> Typed:
        if node.template is None:
            return Typed(operands[0].ir, type_)
        given = tuple(o.ir for o in operands)
        made = lir.Builtin(node.template, given, self.program.ir_type(type_))
        if node.overflow is None:
            return Typed(made, type_)
        held = lir.Local(binding_site("result", node.loc), made.type)
        test = lir.Builtin(node.overflow, (held,), I32)
        checked = lir.If(test, lir.Unreachable(held.type), held)
        return Typed(lir.Let(held.name, made, checked), type_)

    def visit_join(self, node: mir.Join, texts: tuple[Typed, ...]) -> Typed:
        site = binding_site("fmt", node.loc)
        literals = tuple(piece.encode("utf-8") for piece in node.pieces)
        values = tuple(t.ir for t in texts)
        joined = self.program.join_texts(self.slots, literals, values, site)
        return Typed(joined, types.TEXT)

    #
    # Owners
    #

    def visit_own(self, name: str, value: Typed) -> Typed:
        """A value under the name its owner has it by. A constant needs no
        local: it is the same wherever it is read."""
        if isinstance(value.ir, lir.Const | lir.Nothing):
            self.places[name] = value
            return value
        local = self.bind(name, value.type)
        return Typed(lir.Let(name, value.ir, local), value.type)

    def visit_drop(self, owned: Typed) -> Typed:
        return Typed(self.program.drop(owned.type, owned.ir), types.UNIT)

    def visit_dup(self, value: Typed, named: bool) -> Typed:
        """A value with one more owner, which reads it where it is. A name's
        own value (`named`) stays where it is: a frame's bytes outlive every
        use of them. Anything else is read out of something that may be freed
        first, so a memory value is copied into a slot. So is a span: `set`
        rewrites the span its owner holds, which no other owner may share."""
        shared = named and not isinstance(value.type, types.SpanType)
        if not self.program.in_memory(value.type) or shared:
            return self.counted(value)
        copied, slot = self.counted_in_slot(value)
        return Typed(lir.Seq(copied, slot), value.type)

    def counted(self, value: Typed) -> Typed:
        """A value with one more owner of each block it holds, where it is."""
        if not self.context.holds_block(value.type):
            return value
        held = self.slots.local(self.program.ir_type(value.type))
        kept = self.program.keep(value.type, held)
        return Typed(lir.Let(held.name, value.ir, lir.Seq(kept, held)), value.type)

    def counted_in_slot(self, value: Typed) -> tuple[lir.Expr, lir.Frame]:
        """A memory value copied into a slot of its own, with one more owner
        of each block it holds: what does so, and the slot."""
        layout = self.context.layout(value.type)
        slot = self.slots.take(layout)
        copied = lir.Copy(slot, value.ir, layout.size)
        return lir.Seq(copied, self.program.keep(value.type, slot)), slot

    def take_apart(
        self,
        subject: Typed,
        tag: int | None,
        names: tuple[str | None, ...],
    ) -> Apart:
        """Begin to take apart a value its owner lets go of, for the code
        after. The one owner of the value moves each named field out, and
        releases the others. A counted box may have several owners, and then
        one of them counts the fields it names."""
        boxed = isinstance(subject.type, types.BoxType)
        fields = self.read_fields(self.unbox(subject) if boxed else subject, tag)
        unique = self.slots.local(I32) if boxed else None
        named = tuple(zip(names, fields, strict=True))
        binds = tuple(
            (self.bind(name, f.type), self.moved_or_retained(f, unique))
            for name, f in named
            if name is not None
        )
        untaken = self.drop_each(tuple(f for name, f in named if name is None))
        if unique is None:
            return Apart(binds, untaken)
        return self.box_taken_apart(subject, unique, binds, untaken)

    def box_taken_apart(
        self,
        subject: Typed,
        unique: lir.Local,
        binds: tuple[tuple[lir.Local, lir.Expr], ...],
        untaken: tuple[lir.Expr, ...],
    ) -> Apart:
        """A box taken apart: `unique` is bound to whether it has one owner.
        That owner has the block left, which is kept for a box of its size.
        One owner among several gives up its count, and keeps nothing."""
        program, box = self.program, subject.ir
        assert isinstance(subject.type, types.BoxType)
        size = program.box_bytes(subject.type.element)
        kept = Reusable(self.slots.local(program.pointer), size)
        alone = program.compare("eq", program.read_word(box, 0), 1)
        shared = lir.Seq(lir.Call("@last", (box,), I32), lir.Const(program.pointer, 0))
        block = lir.If(unique, effects_then_value(untaken, box), shared)
        self.kept.append(kept)
        return Apart(((unique, alone), *binds, (kept.place, block)), (), kept)

    def visit_take(self, apart: Apart, body: Typed) -> Typed:
        """A block that nothing after took is freed before the code after,
        and not once its value is worked out: a call in tail position then
        stays one."""
        effects, kept = apart.effects, apart.kept
        if kept is not None:
            self.kept.remove(kept)
            if not kept.taken:
                effects = (*effects, self.program.free_kept_block(kept))
        made = let_each(apart.binds, effects_then_value(effects, body.ir))
        return Typed(made, body.type)

    def moved_or_retained(self, value: Typed, unique: lir.Local | None) -> lir.Expr:
        """A part of a value for a name to own. The one owner of the value
        moves the part out, and lets go of the value without releasing it. A
        counted box may have several owners, and then one of them counts the
        part: `unique` says which it is."""
        program = self.program
        if not self.context.holds_block(value.type):
            return self.visit_dup(value, False).ir
        if program.in_memory(value.type):
            layout = self.context.layout(value.type)
            slot = self.slots.take(layout)
            copied = lir.Copy(slot, value.ir, layout.size)
            if unique is None:
                return lir.Seq(copied, slot)
            kept = lir.If(unique, lir.Nothing(), program.keep(value.type, slot))
            return effects_then_value((copied, kept), slot)
        if unique is None:
            return value.ir
        held = self.slots.local(program.ir_type(value.type))
        kept = lir.If(unique, lir.Nothing(), program.keep(value.type, held))
        return lir.Let(held.name, value.ir, lir.Seq(kept, held))

    def drop_each(self, owned: tuple[Typed, ...]) -> tuple[lir.Expr, ...]:
        made = (self.program.drop(o.type, o.ir) for o in owned)
        return tuple(r for r in made if not isinstance(r, lir.Nothing))

    #
    # Blocks kept for reuse
    #

    def new_or_kept_block(self, size: int) -> lir.Expr:
        """A block of a size: one kept for reuse when there is one, which is
        then taken. Its local holds zero when the box had other owners."""
        program = self.program
        made = lir.Call("@alloc", (lir.Const(program.pointer, size),), program.pointer)
        kept = next(
            (k for k in reversed(self.kept) if k.size == size and not k.taken), None
        )
        if kept is None:
            return made
        kept.taken = True
        return lir.If(program.compare("ne", kept.place, 0), kept.place, made)

    def blocks_offered(self) -> tuple[Reusable, ...]:
        """The blocks kept for reuse that a branch may take."""
        return tuple(kept for kept in self.kept if not kept.taken)

    def blocks_taken(self, offered: tuple[Reusable, ...]) -> tuple[bool, ...]:
        """Which of the blocks offered to a branch it took. They are offered
        to the next branch as they were."""
        took = tuple(kept.taken for kept in offered)
        for kept in offered:
            kept.taken = False
        return took

    def join_kept(
        self,
        offered: tuple[Reusable, ...],
        first: tuple[bool, ...],
        second: tuple[bool, ...],
    ) -> tuple[tuple[lir.Expr, ...], tuple[lir.Expr, ...]]:
        """What each of two branches frees on entry: the blocks it leaves
        that the other takes. Each block is then taken on both paths or on
        neither."""
        free = self.program.free_kept_block
        took = tuple(zip(offered, first, second, strict=True))
        for kept, here, there in took:
            kept.taken = here or there
        return (
            tuple(free(kept) for kept, here, there in took if there and not here),
            tuple(free(kept) for kept, here, there in took if here and not there),
        )

    #
    # Boxes
    #

    def visit_box_expr(self, type_: types.BoxType, value: Typed) -> Typed:
        """`&e`: a new box. A counted box's block is a count of 1, then the
        value; an array's length comes between the two. A block kept for
        reuse is taken when it is the right size."""
        program = self.program
        header = program.box_header_bytes(type_.element)
        box = self.slots.local(program.pointer)
        counts = self.new_box_counts(box, value.type)
        fill = (*counts, program.store_value(value.type, box, header, value.ir))
        return Typed(self.filled_box(box, type_.element, fill), type_)

    def visit_boxed_fields(
        self,
        type_: types.BoxType,
        struct: types.StructType,
        chosen: tuple[int, ...],
        values: tuple[Typed, ...],
    ) -> Typed:
        program, context = self.program, self.context
        header = program.box_header_bytes(struct)
        box = self.slots.local(program.pointer)
        stores = self.field_stores(context.fields(struct), chosen, values, box, header)
        fill = (program.write_word(box, 0, 1), *stores_to_make(stores))
        return Typed(self.filled_box(box, struct, fill), type_)

    def visit_boxed_case_expr(
        self,
        type_: types.BoxType,
        case: mir.Case,
        values: tuple[Typed, ...],
    ) -> Typed:
        program, context, enum = self.program, self.context, type_.element
        assert isinstance(enum, types.EnumType)
        if context.nullable_box(enum) is not None:
            return self.visit_box_expr(type_, self.visit_case_expr(case, enum, values))
        fields = context.case_fields(enum, case.tag)
        if not fields:
            address = program.static_case_box(enum, case.tag)
            return Typed(lir.Const(program.pointer, address), type_)
        header = program.box_header_bytes(enum)
        payload = header + context.payload_offset(enum)
        box = self.slots.local(program.pointer)
        stores = (
            store_tag(box, header, case.tag),
            *self.field_stores(fields, case.chosen, values, box, payload),
        )
        fill = (program.write_word(box, 0, 1), *stores_to_make(stores))
        return Typed(self.filled_box(box, enum, fill), type_)

    def filled_box(
        self,
        box: lir.Local,
        element: types.Type,
        fill: tuple[lir.Expr, ...],
    ) -> lir.Expr:
        """A new box of a type, bound to `box` while it is filled."""
        made = self.new_or_kept_block(self.program.box_bytes(element))
        return lir.Let(box.name, made, effects_then_value(fill, box))

    def new_box_counts(self, box: lir.Local, held: types.Type) -> tuple[lir.Expr, ...]:
        if isinstance(held, types.ArrayType):
            return self.program.new_boxed_array(box, held.count)
        return (self.program.write_word(box, 0, 1),)

    def unbox(self, boxed: Typed) -> Typed:
        assert isinstance(boxed.type, types.BoxType)
        element = boxed.type.element
        header = self.program.box_header_bytes(element)
        return Typed(self.program.load_value(element, boxed.ir, header), element)

    #
    # Aggregates
    #

    def visit_array_expr(
        self,
        type_: types.ArrayType,
        values: tuple[Typed, ...],
    ) -> Typed:
        program, context = self.program, self.context
        elements = tuple(v.ir for v in values)
        if context.is_zero_size(type_):
            return Typed(effects_then_value(elements, lir.Nothing()), type_)
        stride = context.layout(type_.element).stride
        slot = self.slots.take(context.layout(type_))
        stores = tuple(
            program.store_value(type_.element, slot, i * stride, e)
            for i, e in enumerate(elements)
        )
        return Typed(effects_then_value(stores, slot), type_)

    def build_fields(
        self,
        type_: types.StructType | types.RecordType,
        chosen: tuple[int, ...],
        values: tuple[Typed, ...],
    ) -> Typed:
        """Write the fields into a new slot. A struct of size zero is not
        built: its fields are evaluated, in order."""
        context = self.context
        if context.is_zero_size(type_):
            evaluated = tuple(v.ir for v in values)
            return Typed(effects_then_value(evaluated, lir.Nothing()), type_)
        slot = self.slots.take(context.layout(type_))
        stores = self.field_stores(context.fields(type_), chosen, values, slot, 0)
        return Typed(effects_then_value(stores, slot), type_)

    def visit_case_expr(
        self,
        case: mir.Case,
        type_: types.Type,
        values: tuple[Typed, ...],
    ) -> Typed:
        """An enum's case: its tag, then each field where the case keeps it."""
        context = self.context
        assert isinstance(type_, types.EnumType)
        if context.nullable_box(type_) is not None:
            return self.nullable_case(type_, values)
        fields = context.case_fields(type_, case.tag)
        payload = context.payload_offset(type_)
        slot = self.slots.take(context.layout(type_))
        stores = (
            store_tag(slot, 0, case.tag),
            *self.field_stores(fields, case.chosen, values, slot, payload),
        )
        return Typed(effects_then_value(stores, slot), type_)

    def field_stores(
        self,
        fields: tuple[types.Field, ...],
        chosen: tuple[int, ...],
        values: tuple[Typed, ...],
        address: lir.Expr,
        start: int,
    ) -> tuple[lir.Expr, ...]:
        """Store the chosen fields from `start` on, each where the layout
        keeps it, in the order the source gives them."""
        offsets, _ = self.context.layout_in_sequence(tuple(f.type for f in fields))
        return tuple(
            self.program.store_value(fields[i].type, address, start + offsets[i], v.ir)
            for i, v in zip(chosen, values, strict=True)
        )

    def nullable_case(self, type_: types.EnumType, values: tuple[Typed, ...]) -> Typed:
        """A case of an enum that is a box's pointer or zero."""
        if not values:
            return Typed(lir.Const(self.program.pointer, 0), type_)
        return Typed(values[0].ir, type_)

    def read_fields(self, subject: Typed, tag: int | None) -> tuple[Typed, ...]:
        """Every field of a struct or a record, or with `tag` of that case of
        an enum, read where the value keeps it."""
        context, type_ = self.context, subject.type
        fields = context.case_fields(type_, tag)
        if context.nullable_box(type_) is not None:
            return tuple(Typed(subject.ir, f.type) for f in fields)
        offsets, _ = context.layout_in_sequence(tuple(f.type for f in fields))
        base = 0
        if isinstance(type_, types.EnumType):
            base = context.payload_offset(type_)
        return tuple(
            Typed(self.program.load_value(f.type, subject.ir, base + offset), f.type)
            for f, offset in zip(fields, offsets, strict=True)
        )

    def visit_is_case(self, subject: Typed, tag: int) -> Typed:
        nullable = self.context.nullable_box(subject.type)
        if nullable is None:
            return Typed(tag_equals(subject.ir, tag), types.BOOL)
        how = "eq" if tag == nullable[1] else "ne"
        return Typed(self.program.compare(how, subject.ir, 0), types.BOOL)

    def visit_index_expr(
        self,
        node: mir.Index,
        element: types.Type,
        receiver: Typed,
        index: Typed,
    ) -> Typed:
        program = self.program
        site = binding_site("span", node.loc)
        at = lir.Local(site + ".index", program.pointer)
        if self.context.is_zero_size(receiver.type):
            return self.index_nothing(element, receiver, index, at)
        held = lir.Local(site, program.pointer)
        count, where = self.count_and_element_address(receiver.type, held, at)
        trap = lir.Unreachable(program.ir_type(element))
        got = program.load_value(element, where)
        checked = lir.If(program.compare("ge_u", at, count), trap, got)
        read = lir.Let(held.name, receiver.ir, lir.Let(at.name, index.ir, checked))
        return Typed(read, element)

    def index_nothing(
        self,
        element: types.Type,
        receiver: Typed,
        index: Typed,
        at: lir.Local,
    ) -> Typed:
        """An array whose values take no room: nothing is stored, but the
        index is still checked."""
        assert isinstance(receiver.type, types.ArrayType)
        stored = self.program.ir_type(element)
        trap = lir.Unreachable(stored)
        inside = lir.Nothing() if isinstance(stored, lir.Empty) else trap
        outside = self.program.compare("ge_u", at, receiver.type.count)
        read = lir.Let(at.name, index.ir, lir.If(outside, trap, inside))
        return Typed(lir.Seq(receiver.ir, read), element)

    def count_and_element_address(
        self,
        type_: types.Type,
        held: lir.Local,
        at: lir.Local,
    ) -> tuple[lir.Expr, lir.Expr]:
        program = self.program
        assert isinstance(type_, types.ArrayType | types.SpanType)
        stride = self.context.layout(type_.element).stride
        if isinstance(type_, types.ArrayType):
            past = program.arithmetic("mul", at, stride)
            count = lir.Const(program.pointer, type_.count)
            return count, program.arithmetic("add", held, past)
        # A span's offset counts elements from the first of its boxed array.
        index = program.arithmetic("add", program.read_word(held, 1), at)
        where = program.array_element(program.read_word(held, 0), index, stride)
        return program.read_word(held, 2), where

    #
    # Closures
    #

    def begin_closure(
        self,
        node: mir.Lambda,
        parameters: tuple[tuple[str, types.Type], ...],
        captures: tuple[Typed, ...],
    ) -> Closure:
        """Start a lambda's code: a function of its own, which is handed the
        closure's environment first and reads its captures out of it."""
        program = self.program
        name = f"{self.function}.{binding_site('closure', node.loc)}"
        slots = Slots(program.pointer)
        taken, given = program.function_parameters(parameters, slots)
        offsets, size = self.environment_layout(captures)
        env = lir.Local(ENV, program.pointer)
        inside = tuple(
            Typed(program.load_value(c.type, env, offset), c.type)
            for c, offset in zip(captures, offsets, strict=True)
        )
        lowerer = Lowerer(program, name, slots, dict(given), inside)
        return Closure(name, lowerer, taken, offsets, size)

    def environment_layout(
        self,
        captures: tuple[Typed, ...],
    ) -> tuple[tuple[int, ...], int]:
        """A closure's environment is a block: a count, a word for its glue,
        then a copy of each captured value. Where each copy is, and the size
        of the block."""
        offsets, layout = self.context.layout_in_sequence(
            tuple(c.type for c in captures)
        )
        header = self.environment_header
        return tuple(header + offset for offset in offsets), header + layout.size

    @property
    def environment_header(self) -> int:
        """An environment starts with a count, then a word for its glue."""
        return 2 * self.program.word

    def visit_lambda_expr(
        self,
        node: mir.Lambda,
        type_: types.FnType,
        closure: Closure,
        captures: tuple[Typed, ...],
        body: Typed,
    ) -> Typed:
        """The closure: its code's index in the table, then its environment."""
        program = self.program
        self.define_closure_code(closure, type_.result, body)
        slot = self.slots.take(self.context.layout(type_))
        code = lir.Store(slot, 0, program.table_index(closure.name), 32)
        if captures:
            made = self.with_new_environment(node, closure, captures, code, slot)
        else:
            made = effects_then_value((code, program.write_word(slot, 1, 0)), slot)
        return Typed(made, type_)

    def with_new_environment(
        self,
        node: mir.Lambda,
        closure: Closure,
        captures: tuple[Typed, ...],
        code: lir.Expr,
        slot: lir.Frame,
    ) -> lir.Expr:
        program = self.program
        box = lir.Local(binding_site("env", node.loc), program.pointer)
        fill = self.fill_environment(closure, captures, box)
        bytes_ = lir.Const(program.pointer, closure.size)
        allocated = lir.Call("@alloc", (bytes_,), program.pointer)
        written = (*fill, code, program.write_word(slot, 1, box))
        return lir.Let(box.name, allocated, effects_then_value(written, slot))

    def define_closure_code(
        self,
        closure: Closure,
        result: types.Type,
        body: Typed,
    ) -> None:
        """A closure's code. It owns the environment it is called with, as
        any parameter, and releases it last."""
        program, slots = self.program, closure.lowerer.slots
        env = lir.Local(ENV, program.pointer)
        taken, returned = program.with_result_parameter((env, *closure.taken), result)
        finished = FunctionEnd(program, result, slots, closure=True).end(body.ir)
        program.functions[closure.name] = lir.Function(
            closure.name, taken, returned, finished, frame=slots.frame
        )

    def fill_environment(
        self,
        closure: Closure,
        captures: tuple[Typed, ...],
        box: lir.Local,
    ) -> tuple[lir.Expr, ...]:
        program = self.program
        glue = program.table_index(self.environment_drop_function(closure, captures))
        return (
            program.write_word(box, 0, 1),
            lir.Store(box, program.word, glue, 32),
            *(
                program.store_value(c.type, box, offset, c.ir)
                for c, offset in zip(captures, closure.offsets, strict=True)
            ),
        )

    def environment_drop_function(
        self,
        closure: Closure,
        captures: tuple[Typed, ...],
    ) -> str:
        """The function that drops each capture of an environment when its
        last owner goes, and frees it: the last capture after the block, as
        what a box holds is."""
        program = self.program
        name = closure.name + ".env"
        env = lir.Local(ENV, program.pointer)
        size = lir.Const(program.pointer, closure.size)
        freed = lir.Call("@free", (env, size), lir.Empty())
        held = tuple(c.type for c in captures)
        parts = program.parts_holding_blocks(held, self.environment_header)
        body = program.parts_released_then(env, parts, freed)
        program.functions[name] = lir.Function(name, (env,), lir.Empty(), body)
        return name

    def visit_call_expr(
        self,
        node: mir.Call,
        result: types.Type,
        callee: Typed,
        arguments: tuple[Typed, ...],
    ) -> Typed:
        """Call the code a closure holds, which takes the closure's
        environment first."""
        program = self.program
        held = lir.Local(binding_site("closure", node.loc), program.pointer)
        code, env = closure_code(held), program.read_word(held, 1)
        call = self.call_function(code, False, arguments, result, env)
        return Typed(lir.Let(held.name, callee.ir, call.ir), result)

    #
    # Calls
    #

    def visit_builtin_call(
        self,
        node: mir.MethodCall,
        method: Builtin,
        result: types.Type,
        given: tuple[Typed, ...],
    ) -> Typed:
        site = binding_site(method.name, node.loc)
        receiver, rest = lir.Nothing(), tuple(a.ir for a in given)
        if not method.static:
            receiver, rest = rest[0], rest[1:]
        made = self.program.lower_builtin(method, self.slots, receiver, rest, site)
        return Typed(made, result)

    def visit_method_call(
        self,
        node: mir.MethodCall,
        method: Method,
        type_arguments: tuple[types.Type, ...],
        result: types.Type,
        given: tuple[Typed, ...],
    ) -> Typed:
        """The callee is lowered for the way it is passed its arguments, as
        the elaborated call says. An argument that holds no block is the same
        lent or handed over, so the callee is not told which it is. Nor is
        the host, which only reads."""
        program, extern = self.program, method.node.link_name is not None
        function = program.elaborated.functions[method.node, node.lent]
        lent = node.lent or (False,) * len(given)
        kept = tuple(
            to and not extern and self.context.holds_block(a.type)
            for a, to in zip(given, lent, strict=True)
        )
        modes = kept if any(kept) else ()
        specialization = Specialization(function, method, type_arguments, modes)
        program.request_specialization(specialization)
        if extern:
            return self.call_extern(specialization.name, given, lent, result)
        return self.call_function(specialization.name, False, given, result)

    def call_extern(
        self,
        name: str,
        arguments: tuple[Typed, ...],
        lent: tuple[bool, ...],
        result: types.Type,
    ) -> Typed:
        """Call a function the host supplies. It only reads what it is
        handed, so what the method was to own is let go of once it returns."""
        ir_type = self.program.ir_type
        places = tuple(self.slots.local(ir_type(a.type)) for a in arguments)
        held = tuple(Typed(p, a.type) for p, a in zip(places, arguments, strict=True))
        owned = tuple(h for h, to in zip(held, lent, strict=True) if not to)
        releases = self.drop_each(owned)
        if not releases:
            return self.call_function(name, True, arguments, result)
        answer = self.slots.local(ir_type(result))
        call = self.call_function(name, True, held, result).ir
        done = lir.Let(answer.name, call, effects_then_value(releases, answer))
        binds = tuple(zip(places, (a.ir for a in arguments), strict=True))
        return Typed(let_each(binds, done), result)

    def call_function(
        self,
        callee: str | lir.Expr,
        extern: bool,
        arguments: tuple[Typed, ...],
        result: types.Type,
        env: lir.Expr | None = None,
    ) -> Typed:
        """Call a function by name, or a closure's code by its table index,
        which takes the closure's environment first.

        A scalar is passed as it is, and a memory value by its address: the
        callee reads it where it is. A memory result is written into a slot
        of this frame, whose address is the call's value.
        """
        program = self.program
        memory = program.in_memory(result)
        into = self.slots.take(self.context.layout(result)) if memory else None
        homes = () if extern else self.argument_homes(arguments, env is not None)
        passed = tuple(a.ir for a in arguments)
        type_ = program.ir_type(result)
        if isinstance(callee, str):
            return Typed(lir.Call(callee, passed, type_, into, homes), result)
        assert env is not None
        made = lir.CallIndirect(callee, (env, *passed), type_, into, homes)
        return Typed(made, result)

    def argument_homes(
        self,
        arguments: tuple[Typed, ...],
        after_env: bool,
    ) -> tuple[lir.Home, ...]:
        """Where each memory argument sits in the callee's frame, which is
        where a tail call moves it."""
        program = self.program
        given = tuple(a.type for a in arguments)
        rooms = program.parameter_rooms(given, Slots(program.pointer))
        return tuple(
            lir.Home(
                index + after_env,
                room.offset,
                self.context.layout(argument.type).size,
                self.is_own_parameter_in_place(argument, room.offset),
            )
            for index, (argument, room) in enumerate(zip(arguments, rooms, strict=True))
            if room is not None
        )

    def is_own_parameter_in_place(self, argument: Typed, offset: int) -> bool:
        """Whether an argument is one of this function's own memory
        parameters, for the same room in the callee's frame as it has in this
        one: a tail call leaves it where it is."""
        at = argument.ir
        while isinstance(at, lir.Seq):
            at = at.then
        if not isinstance(at, lir.Local):
            return False
        return self.slots.given.get(at.name) == (offset, argument.type)


def stores_to_make(stores: tuple[lir.Expr, ...]) -> tuple[lir.Expr, ...]:
    """The stores that fill a block, with the one that waits on a call last
    when nothing after it does: the call is then the last thing the box
    waits on."""
    needed = list(stores)
    waiting = [i for i, s in enumerate(needed) if not is_trivial_store(s)]
    if waiting:
        needed.append(needed.pop(waiting[-1]))
    return tuple(needed)


def is_trivial_store(store: lir.Expr) -> bool:
    """A store of a value that takes no work to have: moving it changes
    nothing."""
    if not isinstance(store, lir.Store):
        return False
    return isinstance(store.value, lir.Local | lir.Const)


def let_each(held: tuple[tuple[lir.Local, lir.Expr], ...], body: lir.Expr) -> lir.Expr:
    for local, value in reversed(held):
        body = lir.Let(local.name, value, body)
    return body


def tag_equals(enum: lir.Expr, tag: int) -> lir.Expr:
    return lir.Builtin(
        f"(i32.eq {{0}} (i32.const {tag}))", (lir.Load(I32, enum, 0, 32),), I32
    )


def store_tag(address: lir.Expr, offset: int, tag: int) -> lir.Expr:
    return lir.Store(address, offset, lir.Const(I32, tag), 32)


def closure_code(closure: lir.Expr) -> lir.Expr:
    """The table index of a closure's code, its first field."""
    return lir.Load(I32, closure, 0, 32)


#
# Pieces of lowered code, and names
#


def effects_in_turn(effects: tuple[lir.Expr, ...]) -> lir.Expr:
    """Evaluate each expression for its effects, in order. The last is the
    whole's last, so a call there is in tail position."""
    if not effects:
        return lir.Nothing()
    return effects_then_value(effects[:-1], effects[-1])


def effects_then_value(effects: tuple[lir.Expr, ...], value: lir.Expr) -> lir.Expr:
    return reduce(lambda acc, e: lir.Seq(e, acc), reversed(effects), value)


# Whether a walk of the blocks a value holds counts one more owner of each,
# or lets go of each.
type Verb = Literal["keep", "drop"]

# The parts of a value that hold blocks: the type of each, and its offset.
type Parts = tuple[tuple[types.Type, int], ...]

SPECIALIZATION_LIMIT = 512

# A frame starts at a multiple of this, which every alignment divides.
FRAME_ALIGN = 16
# The parameter through which a function writes a memory result. No source
# name has `@`.
OUT = "@out"
# Where a function that writes its answer writes it.
INTO = "@into"
# What begins the name of a local that is the lowering's own. No name of an
# elaborated body has `@`.
OWN = "@own."
# The parameter through which a closure's code reads what it captured.
ENV = "@env"
# The emitter's function that gives up one owner of a closure's environment.
RELEASE_ENV = "@release.env"


I32 = lir.Scalar("i32")


def binding_site(name: str, loc: Loc) -> str:
    """Name a local by where it is bound. A site may bind in one function
    more than once, as `f(1)(2)` does, and the emitter numbers them apart."""
    return f"{name}@{loc.span.beg}"
