"""Print the lowered program as Wasm text over one linear memory.

Every decision is already made in the IR, so printing cannot fail. Four things
are settled here because they are properties of where an expression sits or of
the executable as a whole:

- A call in tail position becomes `return_call`, so recursion runs in constant
  stack. Recursion is the language's only loop, which makes this required. In
  a function with a frame, it first gives the frame up, resetting the stack
  pointer; lowering has already worked out what it passes, where that outlives
  the frame.
- A `let` or sequence in operand position is wrapped in a block; in a body or a
  branch, its instructions run in line.
- A `let` gets a Wasm local of its own. A Wasm local belongs to its whole
  function, so a name that the function binds more than once is numbered.
- Memory is laid out from address 0: a few bytes nothing is stored in, so no
  address is 0, the executable's data, the allocator's lists, the stack, then the
  heap. The allocator and the counting of owners are emitted here, as Wasm; no
  host code allocates.
"""

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import cast

from . import lir

__all__ = ["STACK_BYTES", "emit"]


#
# Public API
#


# The stack's size. A call that would pass its end traps.
STACK_BYTES = 1 << 20


def emit(executable: lir.Executable) -> str:
    memory = Memory.of(executable)
    functions = executable.functions
    sections = (
        *(emit_import(f) for f in functions if f.link_name is not None),
        *memory.fields(),
        *table_fields(executable.table),
        *data_fields(executable),
        memory.runtime(),
        *(emit_function(f, memory) for f in functions if f.link_name is None),
    )
    return "(module\n" + "\n".join(s for s in sections if s) + ")\n"


@dataclass(frozen=True)
class Memory:
    """Where memory keeps things, from address 0: the executable's data, the
    allocator's lists of free blocks, the stack, then the heap."""

    pointer: lir.ValType
    lists: int
    stack: int
    heap: int

    @staticmethod
    def of(executable: lir.Executable) -> Memory:
        """The lists are one word each, one for each power of two below the
        number of addresses."""
        lists = round_up(executable.data_end, 16)
        word = word_bytes(executable.pointer)
        stack = lists + 8 * word * word
        return Memory(executable.pointer, lists, stack, stack + STACK_BYTES)

    def fields(self) -> tuple[str, ...]:
        p = self.pointer
        index = "i64 " if p == "i64" else ""
        return (
            f'(memory (export "memory") {index}{self.heap // PAGE + 1})',
            f"(global {SP} (mut {p}) ({p}.const {self.stack}))",
            f"(global {HEAP} (mut {p}) ({p}.const {self.heap}))",
        )

    def runtime(self) -> str:
        word = word_bytes(self.pointer)
        return RUNTIME.format(
            p=self.pointer,
            word=word,
            header=2 * word,
            bits=8 * word,
            shift=word.bit_length() - 1,
            lists=self.lists,
            stack=self.stack,
        )


def word_bytes(pointer: lir.ValType) -> int:
    return 8 if pointer == "i64" else 4


def table_fields(table: tuple[str, ...]) -> tuple[str, ...]:
    declared = f"(table {len(table)} funcref)"
    if not table:
        return (declared,)
    return declared, f"(elem (i32.const 0) func {' '.join(map(identifier, table))})"


def data_fields(executable: lir.Executable) -> tuple[str, ...]:
    p = executable.pointer
    return tuple(
        f"(data ({p}.const {d.address}) {quoted(d.content)})" for d in executable.data
    )


#
# Module fields
#


PAGE = 65536
SP = '$"@sp"'
HEAP = '$"@heap"'
BASE = '$"@base"'

# The allocator and the counting of owners. `p` is the pointer type, `word`
# its size in bytes, `bits` in bits, `shift` the log of `word`, `header` the
# two words a boxed array starts with, `lists` the address of the lists of
# free blocks, and `stack` where they end.
#
# A block's size is rounded up to a power of two, 16 at least, and each size
# has a list of the blocks freed at it, linked through their first words. An
# empty list takes a block from the end of the heap, growing the memory. A
# size of half the addresses or more has no list, and traps, as does a block
# past the last address. Whoever frees a block says its size, so a block
# carries none.
#
# A counted block starts with its count of owners. A count of -1 marks data
# the executable came with, which is never freed. `@last` gives up one owner and
# says whether none is left; what the block held is then for the caller to
# drop. `snail_alloc_bytes` makes a boxed array of bytes for the host to fill:
# a count of 1, the length, then the bytes. `snail_live_blocks` is how many
# blocks are allocated and not freed, which a program ends with at 0.
RUNTIME = """\
(global $"@live" (mut i32) (i32.const 0))
(func $"@list" (param $size {p}) (result {p})
  ({p}.add
    ({p}.const {lists})
    ({p}.shl
      ({p}.sub
        ({p}.const {bits})
        ({p}.clz
          ({p}.sub
            (select
              (local.get $size)
              ({p}.const 16)
              ({p}.gt_u (local.get $size) ({p}.const 16)))
            ({p}.const 1))))
      ({p}.const {shift}))))
(func $"@alloc" (param $size {p}) (result {p})
  (local $list {p})
  (local $at {p})
  (local $end {p})
  (global.set $"@live" (i32.add (global.get $"@live") (i32.const 1)))
  (local.set $list (call $"@list" (local.get $size)))
  (if ({p}.ge_u (local.get $list) ({p}.const {stack})) (then (unreachable)))
  (local.set $at ({p}.load (local.get $list)))
  (if ({p}.ne (local.get $at) ({p}.const 0))
    (then
      ({p}.store (local.get $list) ({p}.load (local.get $at)))
      (return (local.get $at))))
  (local.set $at (global.get $"@heap"))
  (local.set $end
    ({p}.add
      (local.get $at)
      ({p}.shl
        ({p}.const 1)
        ({p}.shr_u ({p}.sub (local.get $list) ({p}.const {lists})) ({p}.const {shift})))))
  (if ({p}.lt_u (local.get $end) (local.get $at)) (then (unreachable)))
  (if ({p}.gt_u
        ({p}.shr_u ({p}.add (local.get $end) ({p}.const 65535)) ({p}.const 16))
        (memory.size))
    (then
      (if ({p}.eq
            (memory.grow
              ({p}.sub
                ({p}.shr_u ({p}.add (local.get $end) ({p}.const 65535)) ({p}.const 16))
                (memory.size)))
            ({p}.const -1))
        (then (unreachable)))))
  (global.set $"@heap" (local.get $end))
  (local.get $at))
(func $"@free" (param $at {p}) (param $size {p})
  (local $list {p})
  (global.set $"@live" (i32.sub (global.get $"@live") (i32.const 1)))
  (local.set $list (call $"@list" (local.get $size)))
  ({p}.store (local.get $at) ({p}.load (local.get $list)))
  ({p}.store (local.get $list) (local.get $at)))
(func $"@retain" (param $at {p})
  (if ({p}.eqz (local.get $at)) (then (return)))
  (if ({p}.lt_s ({p}.load (local.get $at)) ({p}.const 0)) (then (return)))
  ({p}.store (local.get $at) ({p}.add ({p}.load (local.get $at)) ({p}.const 1))))
(func $"@last" (param $at {p}) (result i32)
  (local $count {p})
  (if ({p}.eqz (local.get $at)) (then (return (i32.const 0))))
  (local.set $count ({p}.load (local.get $at)))
  (if ({p}.lt_s (local.get $count) ({p}.const 0)) (then (return (i32.const 0))))
  (if ({p}.eqz (local.get $count)) (then (unreachable)))
  (local.set $count ({p}.sub (local.get $count) ({p}.const 1)))
  ({p}.store (local.get $at) (local.get $count))
  ({p}.eqz (local.get $count)))
(func $"@release.env" (param $env {p})
  (if (call $"@last" (local.get $env))
    (then
      (return_call_indirect (param {p})
        (local.get $env)
        (i32.load offset={word} (local.get $env))))))
(func $"@alloc_bytes" (export "snail_alloc_bytes") (param $length {p}) (result {p})
  (local $box {p})
  (local.set $box
    (call $"@alloc" ({p}.add (local.get $length) ({p}.const {header}))))
  ({p}.store (local.get $box) ({p}.const 1))
  ({p}.store offset={word} (local.get $box) (local.get $length))
  (local.get $box))
(func (export "snail_live_blocks") (result i32)
  (global.get $"@live"))"""


def emit_import(function: lir.Function) -> str:
    """Import an extern. A unit result is the i32 a JS `undefined` converts to: 0."""
    assert function.link_name is not None
    return (
        f'(import "snail_runtime" {quoted(function.link_name)} '
        f"(func {identifier(function.name)} {signature(function)}))"
    )


@dataclass(frozen=True)
class Context:
    """What an expression's place in its function decides: the pointer type,
    where the stack ends, and the function's frame."""

    pointer: lir.ValType
    limit: int
    frame: int


def emit_function(function: lir.Function, memory: Memory) -> str:
    assert function.body is not None
    context = Context(memory.pointer, memory.heap, function.frame)
    scoped = Renaming({p.name for p in function.parameters}).rename(function.body, {})
    body = instructions_for(scoped, True, context)
    if function.frame:
        body = (*enter_frame(context), *body, *leave_frame(function.result))
    locals_ = {
        **{n: t for n, t in bound_locals(scoped) if not isinstance(t, lir.Empty)},
        **frame_locals(function, memory.pointer),
    }
    spelled = "".join(
        f"\n  (local {identifier(n)} {value_type(t)})" for n, t in locals_.items()
    )
    export = f" (export {quoted(function.export)})" if function.export else ""
    return (
        f"(func {identifier(function.name)}{export} {signature(function)}{spelled}\n"
        f"{indented(body)})"
    )


def enter_frame(context: Context) -> tuple[str, ...]:
    """Take a frame from the stack; a call that would pass its end traps."""
    p = context.pointer
    return (
        f"(local.set {BASE} (global.get {SP}))",
        f"(global.set {SP} ({p}.add (local.get {BASE}) ({p}.const {context.frame})))",
        f"(if ({p}.gt_u (global.get {SP}) ({p}.const {context.limit}))"
        " (then (unreachable)))",
    )


def leave_frame(result: lir.Type) -> tuple[str, ...]:
    """Give the frame back, keeping the result that is on Wasm's stack."""
    leave = f"(global.set {SP} (local.get {BASE}))"
    if isinstance(result, lir.Empty):
        return (leave,)
    return '(local.set $"@result")', leave, '(local.get $"@result")'


def frame_locals(function: lir.Function, pointer: lir.ValType) -> dict[str, lir.Type]:
    if not function.frame:
        return {}
    if isinstance(function.result, lir.Empty):
        return {"@base": lir.Scalar(pointer)}
    return {"@base": lir.Scalar(pointer), "@result": function.result}


@dataclass
class Renaming:
    """Name each `let` apart from every other binding in its function.

    A `let` binds its name in its body alone, so one function may bind a name
    twice, even at two types: `f(1)(2)` binds `closure@1:1` for each call. The
    first binding of a name keeps it; a later one is numbered.
    """

    taken: set[str]

    def fresh(self, name: str) -> str:
        count, candidate = 1, name
        while candidate in self.taken:
            count += 1
            candidate = f"{name}#{count}"
        self.taken.add(candidate)
        return candidate

    def rename(self, expr: lir.Expr, names: Mapping[str, str]) -> lir.Expr:
        match expr:
            case lir.Local(name=name):
                return replace(expr, name=names.get(name, name))
            case lir.Let(name=name, value=value, body=inner):
                value = self.rename(value, names)
                bound = self.fresh(name)
                inside = self.rename(inner, {**names, name: bound})
                return lir.Let(bound, value, inside)
            case _:
                return lir.map_children(expr, lambda e: self.rename(e, names))


def signature(function: lir.Function) -> str:
    parameters = " ".join(
        f"(param {identifier(p.name)} {value_type(p.type)})"
        for p in function.parameters
        if not isinstance(p.type, lir.Empty)
    )
    return f"{parameters}{result_clause(function.result)}"


def result_clause(type_: lir.Type) -> str:
    """A result clause; a type of size zero has none."""
    return "" if isinstance(type_, lir.Empty) else f" (result {value_type(type_)})"


#
# Expressions
#


def instructions_for(expr: lir.Expr, tail: bool, context: Context) -> tuple[str, ...]:
    """Instructions that leave the expression's value on the stack.

    A value of size zero leaves nothing, but what computes it still runs.
    """
    match expr:
        case lir.Let(value=value, body=body) if isinstance(value.type, lir.Empty):
            return (
                *instructions_for(value, False, context),
                *instructions_for(body, tail, context),
            )
        case lir.Let(name=name, value=value, body=body):
            return (
                f"(local.set {identifier(name)} {operand(value, context)})",
                *instructions_for(body, tail, context),
            )
        case lir.Seq(first=first, then=then):
            return (
                *run_for_effects(first, context),
                *instructions_for(then, tail, context),
            )
        case lir.Call(into=into) | lir.CallIndirect(into=into) if into is not None:
            # The callee writes its result at `into`, which is the call's value.
            made = call_instruction(expr, "call", (*expr.arguments, into), context)
            return (made, *instructions_for(into, False, context))
        case lir.Call() | lir.CallIndirect() if tail and context.frame:
            return framed_tail_call(expr, context)
        case _:
            return (one_instruction(expr, tail, context),)


def framed_tail_call(
    expr: lir.Call | lir.CallIndirect, context: Context
) -> tuple[str, ...]:
    """Give the frame up, then call. Lowering has worked out every operand
    before, so none reads the frame or calls what would take its place."""
    index = (expr.index,) if isinstance(expr, lir.CallIndirect) else ()
    assert all(
        isinstance(o, lir.Local | lir.Const | lir.Frame | lir.Nothing)
        for o in (*expr.arguments, *index)
    )
    leave = f"(global.set {SP} (local.get {BASE}))"
    return leave, one_instruction(expr, True, context)


def call_instruction(
    expr: lir.Call | lir.CallIndirect,
    how: str,
    arguments: tuple[lir.Expr, ...],
    context: Context,
) -> str:
    """A call instruction; a call through the table spells its type in line."""
    spelled = operands(arguments, context)
    if isinstance(expr, lir.Call):
        return f"({how} {identifier(expr.function)} {spelled})"
    taken = " ".join(
        f"(param {value_type(a.type)})"
        for a in arguments
        if not isinstance(a.type, lir.Empty)
    )
    returned = "" if expr.into is not None else result_clause(expr.type)
    index = operand(expr.index, context)
    return f"({how}_indirect {taken}{returned} {spelled} {index})"


def run_for_effects(expr: lir.Expr, context: Context) -> tuple[str, ...]:
    """Run an expression for its effects alone."""
    if isinstance(expr.type, lir.Empty):
        return instructions_for(expr, False, context)
    return (f"(drop {operand(expr, context)})",)


def operand(expr: lir.Expr, context: Context) -> str:
    """One folded instruction, as an operand must be."""
    instructions = instructions_for(expr, False, context)
    if len(instructions) == 1:
        return instructions[0]
    if not instructions:
        return "(nop)"
    return f"(block{result_clause(expr.type)}\n{indented(instructions)})"


def one_instruction(expr: lir.Expr, tail: bool, context: Context) -> str:
    p = context.pointer
    match expr:
        case lir.Const(type=type_, value=value):
            return f"({type_.valtype}.const {value})"
        case lir.Nothing():
            return "(nop)"
        case lir.Local(type=lir.Empty()):
            return "(nop)"
        case lir.Local(name=name):
            return f"(local.get {identifier(name)})"
        case lir.If():
            return if_instruction(expr, tail, context)
        case lir.Builtin(template=template, operands=values):
            return template.format(*(operand(v, context) for v in values))
        case lir.Call() | lir.CallIndirect():
            how = "return_call" if tail else "call"
            return call_instruction(expr, how, expr.arguments, context)
        case lir.FunctionIndex(index=index):
            return f"(i32.const {index})"
        case lir.Load(address=address, offset=offset):
            return f"({load_opcode(expr)}{offset_clause(offset)} {operand(address, context)})"
        case lir.Store():
            return store_instruction(expr, context)
        case lir.Copy(target=target, source=source, size=size):
            to, from_ = operand(target, context), operand(source, context)
            count = (
                f"({p}.const {size})"
                if isinstance(size, int)
                else operand(size, context)
            )
            return f"(memory.copy {to} {from_} {count})"
        case lir.Frame(offset=offset):
            return address_plus(f"(local.get {BASE})", offset, p)
        case lir.Unreachable():
            return "(unreachable)"
        case lir.Let() | lir.Seq():
            return operand(expr, context)


def if_instruction(expr: lir.If, tail: bool, context: Context) -> str:
    then = indented(instructions_for(expr.then, tail, context), 2)
    otherwise = indented(instructions_for(expr.otherwise, tail, context), 2)
    return (
        f"(if{result_clause(expr.type)} {operand(expr.condition, context)}\n"
        f"  (then\n{then})\n"
        f"  (else\n{otherwise}))"
    )


def store_instruction(expr: lir.Store, context: Context) -> str:
    assert isinstance(expr.value.type, lir.Scalar)
    valtype = expr.value.type.valtype
    narrow = str(expr.width) if valtype == "i32" and expr.width < 32 else ""
    address, value = operand(expr.address, context), operand(expr.value, context)
    return f"({valtype}.store{narrow}{offset_clause(expr.offset)} {address} {value})"


def load_opcode(expr: lir.Load) -> str:
    valtype = expr.type.valtype
    if valtype == "i32" and expr.width < 32:
        return f"i32.load{expr.width}_{'s' if expr.signed else 'u'}"
    return f"{valtype}.load"


def offset_clause(offset: int) -> str:
    return f" offset={offset}" if offset else ""


def address_plus(address: str, offset: int, pointer: lir.ValType) -> str:
    return (
        f"({pointer}.add {address} ({pointer}.const {offset}))" if offset else address
    )


def bound_locals(expr: lir.Expr) -> Iterator[tuple[str, lir.Type]]:
    """Every local a body binds, with its type."""
    if isinstance(expr, lir.Let):
        yield expr.name, expr.value.type
    for child in subexpressions(expr):
        yield from bound_locals(child)


def subexpressions(expr: lir.Expr) -> tuple[lir.Expr, ...]:
    """The expressions directly inside one."""
    found: list[lir.Expr] = []
    for f in dataclasses.fields(expr):
        value = cast(object, getattr(expr, f.name))
        if isinstance(value, lir.EXPRESSIONS):
            found.append(value)
        elif isinstance(value, tuple):
            items = cast(tuple[object, ...], value)
            found.extend(i for i in items if isinstance(i, lir.EXPRESSIONS))
    return tuple(found)


#
# Spelling
#


def value_type(type_: lir.Type) -> str:
    match type_:
        case lir.Scalar(valtype=valtype):
            return valtype
        case lir.Empty():
            raise AssertionError("a value of size zero has no Wasm type")


def identifier(name: str) -> str:
    """A quoted identifier, so names can read as source spells them."""
    return f'$"{name}"'


def quoted(text: str | bytes) -> str:
    # WAT strings use byte escapes, not JSON's Unicode escapes.
    content = text.encode() if isinstance(text, str) else text
    return (
        '"'
        + "".join(
            chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:02x}"
            for b in content
        )
        + '"'
    )


def operands(exprs: tuple[lir.Expr, ...], context: Context) -> str:
    return " ".join(operand(e, context) for e in exprs)


def indented(lines: tuple[str, ...], depth: int = 1) -> str:
    prefix = "  " * depth
    return "\n".join(prefix + line.replace("\n", "\n" + prefix) for line in lines)


def round_up(value: int, to: int) -> int:
    return (value + to - 1) // to * to
