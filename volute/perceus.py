"""Perceus ownership insertion, tail-call promotion, and static MIR verification.

Reads raw value-level ANF `mir.Program` (no RC ops) and produces a verified
`mir.Program` with exact move-by-default semantics, eager drops on branch entry
and before calls, duplicate-operand `Dup`, `TailCall` promotion, and per-call
`live_rc` sets (for Phase 4 forced-unwind landing pads).
"""

from dataclasses import dataclass, field, replace

from . import mir
from .excepts import InternalError

__all__ = ["apply", "verify"]


#
# Public API
#


def apply(program: mir.Program) -> mir.Program:
    """Insert Perceus `Move`/`Dup`/`Drop`, promote `TailCall`, annotate `live_rc`, and verify."""
    extern_names = frozenset(e.name for e in program.externs)
    never_callees = frozenset(
        f.name for f in program.functions if f.returns_never
    ) | frozenset(e.name for e in program.externs if e.returns_never)
    tailcc_shapes = {
        f.name: ret_shape(f)
        for f in program.functions
        if f.export is None and not f.returns_never
    }
    transformed = tuple(
        FnPerceus(fn, extern_names, never_callees, tailcc_shapes).run()
        for fn in program.functions
    )
    result = replace(program, functions=transformed)
    verify(result)
    return result


def verify(program: mir.Program) -> None:
    """Statically verify Perceus ownership balance on every path of every MIR function."""
    extern_names = frozenset(e.name for e in program.externs)
    never_callees = frozenset(
        f.name for f in program.functions if f.returns_never
    ) | frozenset(e.name for e in program.externs if e.returns_never)
    for fn in program.functions:
        verify_function(fn, extern_names, never_callees)


#
# 2-fact backward Perceus transformation and TailCall promotion
#


type RetShape = tuple[str, mir.ValType | None]


def ret_shape(fn: mir.Function) -> RetShape:
    if fn.ret_slot is not None:
        return ("slot", None)
    return ("scalar", fn.result_scalar)


@dataclass
class FnPerceus:
    fn: mir.Function
    extern_names: frozenset[str]
    never_callees: frozenset[str]
    tailcc_shapes: dict[str, RetShape]
    locals: list[mir.LocalDecl] = field(init=False)
    owning: set[int] = field(init=False)

    def __post_init__(self) -> None:
        self.locals = list(self.fn.locals)
        self.owning = {
            d.id for d in self.fn.locals if d.id != self.fn.ret_slot and d.layout.has_rc
        }

    def run(self) -> mir.Function:
        body, live_entry = self._transform_block(self.fn.body, frozenset(), {})
        # Unused owning parameters are dropped eagerly at function entry.
        entry_drops: list[mir.Stmt] = [
            mir.Drop(pid)
            for pid in self.fn.param_locals
            if pid in self.owning and pid not in live_entry
        ]
        full_body = tuple(entry_drops) + body
        promoted = (
            self._promote_tail_calls(full_body) if self.fn.export is None else full_body
        )
        return replace(self.fn, locals=tuple(self.locals), body=promoted)

    def _fresh_dup(self, src: int) -> int:
        decl = self.locals[src]
        lid = len(self.locals)
        self.locals.append(mir.LocalDecl(lid, "$dup", decl.storage, decl.layout))
        self.owning.add(lid)
        return lid

    def _transform_block(
        self,
        stmts: tuple[mir.Stmt, ...],
        live_out: frozenset[int],
        outer_raw: dict[int, frozenset[int]],
    ) -> tuple[tuple[mir.Stmt, ...], frozenset[int]]:
        # Forward scan within this block (including `If` branches for outer spans)
        # to map raw `Ptr<T>` locals produced by `SpanRaw` / `Move` to their
        # enclosing owning `Span<T>` locals so Perceus keeps them alive.
        raw_owners, _ = scan_raw_owners(stmts, outer_raw, self.owning)

        live: set[int] = set(live_out)
        rev: list[mir.Stmt] = []

        for stmt in reversed(stmts):
            match stmt:
                case mir.Unreachable():
                    rev.append(stmt)
                    live.clear()
                case mir.Return(value=val):
                    rev.append(stmt)
                    live.clear()
                    if val is not None and val in self.owning:
                        live.add(val)
                case mir.If(cond=cond, then=then_body, otherwise=else_body):
                    after_if = frozenset(live)
                    then_out, live_then = self._transform_block(
                        then_body, after_if, raw_owners
                    )
                    else_out, live_else = self._transform_block(
                        else_body, after_if, raw_owners
                    )
                    dead_then = sorted(live_else - live_then)
                    if dead_then:
                        then_out = (*(mir.Drop(lid) for lid in dead_then), *then_out)
                    dead_else = sorted(live_then - live_else)
                    if dead_else:
                        else_out = (*(mir.Drop(lid) for lid in dead_else), *else_out)
                    rev.append(mir.If(cond, then_out, else_out))
                    live = set(live_then | live_else)
                case mir.Move(dst=dst, src=src):
                    # Unused owning destination: drop immediately after.
                    if dst in self.owning and dst not in live:
                        rev.append(mir.Drop(dst))
                    live.discard(dst)
                    if src in self.owning:
                        if src in live:
                            rev.append(mir.Dup(dst, src))
                        else:
                            rev.append(mir.Move(dst, src))
                            live.add(src)
                    else:
                        rev.append(mir.Move(dst, src))
                case _:
                    self._transform_simple(stmt, live, rev, raw_owners)

        rev.reverse()
        return tuple(rev), frozenset(live)

    def _transform_simple(
        self,
        stmt: mir.Stmt,
        live: set[int],
        rev: list[mir.Stmt],
        raw_owners: dict[int, frozenset[int]],
    ) -> None:
        diverges = (
            isinstance(stmt, mir.Call) and stmt.callee in self.never_callees
        ) or (isinstance(stmt, mir.Await) and stmt.returns_never)
        dst = def_of(stmt)
        if diverges:
            live.clear()
        else:
            if dst is not None and dst in self.owning and dst not in live:
                rev.append(mir.Drop(dst))
            if dst is not None:
                live.discard(dst)

        borrows = list(borrow_uses(stmt, self.extern_names, self.owning))
        for u in all_uses(stmt):
            owners = raw_owners.get(u)
            if owners:
                borrows.extend(sorted(owners))

        seen_borrows: set[int] = set()
        if borrows:
            post_drops: list[mir.Stmt] = []
            for u in borrows:
                if u not in seen_borrows:
                    seen_borrows.add(u)
                    if not diverges and u not in live:
                        post_drops.append(mir.Drop(u))
            for drop in reversed(post_drops):
                rev.append(drop)

        live.update(seen_borrows)
        live_across = tuple(sorted(live))
        ops = owned_uses(stmt, self.extern_names, self.owning)
        if not ops:
            if isinstance(stmt, mir.Call | mir.Await | mir.TaskRun | mir.ContResume):
                rev.append(replace(stmt, live_rc=live_across))
            else:
                rev.append(stmt)
            return

        # Owning / consuming operands: walk right-to-left so duplicate operands
        # move on their last occurrence and `Dup` on earlier occurrences.
        dups: list[mir.Stmt] = []
        replacements: dict[int, int] = {}
        for idx in range(len(ops) - 1, -1, -1):
            u = ops[idx]
            if u in live:
                tmp = self._fresh_dup(u)
                dups.append(mir.Dup(tmp, u))
                replacements[idx] = tmp
            else:
                live.add(u)
        rewritten = replace_owned_uses(stmt, self.owning, replacements)
        if isinstance(rewritten, mir.Call | mir.Await | mir.TaskRun | mir.ContResume):
            rewritten = replace(rewritten, live_rc=live_across)
        rev.append(rewritten)
        # Emit `Dup`s in left-to-right operand order before `rewritten`.
        for dup in dups:
            rev.append(dup)

    def _can_tail_call(self, call: mir.Call, target: int | None) -> bool:
        return (
            not call.live_rc
            and call.dst == target
            and self.tailcc_shapes.get(call.callee) == ret_shape(self.fn)
        )

    def _promote_tail_calls(
        self,
        stmts: tuple[mir.Stmt, ...],
        target: int | None = None,
        *,
        in_tail: bool = False,
    ) -> tuple[mir.Stmt, ...]:
        if not stmts:
            return stmts
        last = stmts[-1]
        if isinstance(last, mir.Return):
            ret_target = (
                self.fn.ret_slot if self.fn.ret_slot is not None else last.value
            )
            prefix = self._promote_tail_calls(stmts[:-1], ret_target, in_tail=True)
            if block_terminates(prefix, self.never_callees):
                return prefix
            return (*prefix, last)
        if not in_tail:
            return stmts
        if isinstance(last, mir.If):
            return (
                *stmts[:-1],
                mir.If(
                    last.cond,
                    self._promote_tail_calls(last.then, target, in_tail=True),
                    self._promote_tail_calls(last.otherwise, target, in_tail=True),
                ),
            )
        if isinstance(last, mir.Call) and self._can_tail_call(last, target):
            return (*stmts[:-1], mir.TailCall(last.callee, last.args))
        if isinstance(last, mir.Move) and last.dst == target:
            prefix = self._promote_tail_calls(stmts[:-1], last.src, in_tail=True)
            if prefix != stmts[:-1]:
                if block_terminates(prefix, self.never_callees):
                    return prefix
                return (*prefix, last)
        return stmts


#
# Statement operand queries
#


def scan_raw_owners(
    stmts: tuple[mir.Stmt, ...],
    outer_raw: dict[int, frozenset[int]],
    owning: set[int],
) -> tuple[dict[int, frozenset[int]], set[int]]:
    """Map `Ptr<T>` locals to enclosing owning `Span<T>` locals across straight-line and `If` blocks."""
    raw = dict(outer_raw)
    defined: set[int] = set()
    for stmt in stmts:
        d = def_of(stmt)
        if d is not None:
            defined.add(d)
        match stmt:
            case mir.SpanRaw(dst=d, src=s) if s in owning:
                raw[d] = frozenset((s,))
            case mir.Move(dst=d, src=s) if s in raw:
                raw[d] = raw[s]
            case mir.If(then=yes, otherwise=no):
                yes_raw, yes_def = scan_raw_owners(yes, raw, owning)
                no_raw, no_def = scan_raw_owners(no, raw, owning)
                for k in yes_def | no_def:
                    ext = (yes_raw.get(k, frozenset()) - yes_def) | (
                        no_raw.get(k, frozenset()) - no_def
                    )
                    if ext:
                        raw[k] = ext
                    defined.add(k)
            case _:
                pass
    return raw, defined


def block_terminates(
    stmts: tuple[mir.Stmt, ...], never_callees: frozenset[str]
) -> bool:
    for stmt in stmts:
        match stmt:
            case mir.Unreachable() | mir.Return() | mir.TailCall():
                return True
            case mir.Call(callee=callee) if callee in never_callees:
                return True
            case mir.Await(returns_never=True):
                return True
            case mir.If(then=yes, otherwise=no):
                if block_terminates(yes, never_callees) and block_terminates(
                    no, never_callees
                ):
                    return True
            case _:
                pass
    return False


def def_of(stmt: mir.Stmt) -> int | None:
    match stmt:
        case (
            mir.ConstScalar(dst=d)
            | mir.ConstBytes(dst=d)
            | mir.InitBytes(dst=d)
            | mir.Move(dst=d)
            | mir.Dup(dst=d)
            | mir.Unary(dst=d)
            | mir.Binary(dst=d)
            | mir.Convert(dst=d)
            | mir.LoadTag(dst=d)
            | mir.Assemble(dst=d)
            | mir.AllocArc(dst=d)
            | mir.ArrayToSpan(dst=d)
            | mir.SpanAlloc(dst=d)
            | mir.SpanLen(dst=d)
            | mir.SpanRaw(dst=d)
            | mir.SpanSubspan(dst=d)
            | mir.SpanSet(dst=d)
            | mir.TaskStart(dst=d)
            | mir.ContBind(dst=d)
        ):
            return d
        case (
            mir.Project(dst=d)
            | mir.IndexLoad(dst=d)
            | mir.LoadArc(dst=d)
            | mir.Call(dst=d)
            | mir.Await(dst=d)
        ):
            return d
        case (
            mir.Drop()
            | mir.TailCall()
            | mir.TaskRun()
            | mir.ContResume()
            | mir.If()
            | mir.Return()
            | mir.Unreachable()
        ):
            return None


def all_uses(stmt: mir.Stmt) -> tuple[int, ...]:
    match stmt:
        case mir.Call(args=args) | mir.TailCall(args=args) | mir.Await(args=args):
            return args
        case mir.TaskStart(body=b, stack_size=s):
            return (b, s) if b is not None else (s,)
        case mir.TaskRun(task=t):
            return (t,)
        case mir.ContResume(cont=c, value=v) | mir.ContBind(cont=c, value=v):
            return (c, v) if v is not None else (c,)
        case mir.Assemble(fields=fields):
            return tuple(src for _, src in fields)
        case mir.AllocArc(src=s) | mir.ArrayToSpan(src=s) | mir.SpanAlloc(fill=s):
            return (s,) if s is not None else ()
        case mir.SpanSet(src=s, index=ix, value=v):
            return (s, ix, v) if v is not None else (s, ix)
        case mir.Unary(operand=s) | mir.Convert(operand=s):
            return (s,)
        case mir.Binary(left=a, right=b):
            return (a, b)
        case _:
            return ()


def borrow_uses(
    stmt: mir.Stmt, extern_names: frozenset[str], owning: set[int]
) -> tuple[int, ...]:
    match stmt:
        case (
            mir.LoadTag(src=s)
            | mir.Project(src=s)
            | mir.LoadArc(src=s)
            | mir.SpanLen(src=s)
            | mir.SpanRaw(src=s)
        ):
            return (s,) if s in owning else ()
        case mir.IndexLoad(src=s):
            return (s,) if s is not None and s in owning else ()
        case mir.SpanAlloc(fill=f):
            return (f,) if f is not None and f in owning else ()
        case mir.Call(callee=callee, args=args) if callee in extern_names:
            return tuple(a for a in args if a in owning)
        case _:
            return ()


def owned_uses(
    stmt: mir.Stmt, extern_names: frozenset[str], owning: set[int]
) -> tuple[int, ...]:
    match stmt:
        case mir.Assemble(fields=fields):
            return tuple(src for _, src in fields if src in owning)
        case mir.AllocArc(src=s) | mir.ArrayToSpan(src=s):
            return (s,) if s is not None and s in owning else ()
        case mir.SpanSubspan(src=s):
            return (s,) if s in owning else ()
        case mir.SpanSet(src=s, value=v):
            items: list[int] = []
            if s in owning:
                items.append(s)
            if v is not None and v in owning:
                items.append(v)
            return tuple(items)
        case mir.Call(callee=callee, args=args) if callee not in extern_names:
            return tuple(a for a in args if a in owning)
        case mir.Await(args=args):
            return tuple(a for a in args if a in owning)
        case mir.TaskStart(body=b):
            return (b,) if b is not None and b in owning else ()
        case mir.TaskRun(task=t):
            return (t,) if t in owning else ()
        case mir.ContResume(cont=c, value=v) | mir.ContBind(cont=c, value=v):
            items_c: list[int] = []
            if c in owning:
                items_c.append(c)
            if v is not None and v in owning:
                items_c.append(v)
            return tuple(items_c)
        case _:
            return ()


def replace_owned_seq(
    args: tuple[int, ...], owning: set[int], replacements: dict[int, int]
) -> tuple[int, ...]:
    idx = 0
    out: list[int] = []
    for a in args:
        if a in owning:
            out.append(replacements.get(idx, a))
            idx += 1
        else:
            out.append(a)
    return tuple(out)


def replace_owned_pair(
    first: int, second: int | None, owning: set[int], replacements: dict[int, int]
) -> tuple[int, int | None]:
    idx = 0
    new_first = first
    if first in owning:
        new_first = replacements.get(idx, first)
        idx += 1
    new_second = second
    if second is not None and second in owning:
        new_second = replacements.get(idx, second)
    return new_first, new_second


def replace_owned_uses(
    stmt: mir.Stmt, owning: set[int], replacements: dict[int, int]
) -> mir.Stmt:
    if not replacements:
        return stmt
    match stmt:
        case mir.Assemble(dst=d, tag=tag, fields=fields):
            new_srcs = replace_owned_seq(
                tuple(src for _, src in fields), owning, replacements
            )
            return mir.Assemble(
                d,
                tag,
                tuple(
                    (off, src) for (off, _), src in zip(fields, new_srcs, strict=True)
                ),
            )
        case mir.AllocArc(dst=d, src=s, box_id=bid):
            assert s is not None
            return mir.AllocArc(d, replacements.get(0, s), bid)
        case mir.ArrayToSpan(dst=d, src=s, length=length, span_id=sid):
            assert s is not None
            return mir.ArrayToSpan(d, replacements.get(0, s), length, sid)
        case mir.SpanSubspan(dst=d, src=s, start=st, length=ln, span_id=sid):
            return mir.SpanSubspan(d, replacements.get(0, s), st, ln, sid)
        case mir.SpanSet(dst=d, src=s, index=ix, value=v, span_id=sid):
            new_s, new_v = replace_owned_pair(s, v, owning, replacements)
            return mir.SpanSet(d, new_s, ix, new_v, sid)
        case mir.Call(dst=d, callee=callee, args=args, live_rc=live_rc):
            return mir.Call(
                d, callee, replace_owned_seq(args, owning, replacements), live_rc
            )
        case mir.Await(
            dst=d, callee=callee, args=args, live_rc=live_rc, returns_never=rn
        ):
            return mir.Await(
                d, callee, replace_owned_seq(args, owning, replacements), live_rc, rn
            )
        case mir.TaskStart(dst=d, body=b, stack_size=s, entry_fn=ef):
            assert b is not None
            return mir.TaskStart(d, replacements.get(0, b), s, ef)
        case mir.TaskRun(task=t, live_rc=live_rc):
            return mir.TaskRun(replacements.get(0, t), live_rc)
        case mir.ContResume(cont=c, value=v, live_rc=live_rc):
            new_c, new_v = replace_owned_pair(c, v, owning, replacements)
            return mir.ContResume(new_c, new_v, live_rc)
        case mir.ContBind(dst=d, cont=c, value=v):
            new_c, new_v = replace_owned_pair(c, v, owning, replacements)
            return mir.ContBind(d, new_c, new_v)
        case _:
            raise InternalError(f"cannot replace owned uses on {stmt!r}")


#
# Static ownership verifier (`mir.Function -> None`)
#


def verify_function(
    fn: mir.Function,
    extern_names: frozenset[str],
    never_callees: frozenset[str],
) -> None:
    owning = {d.id for d in fn.locals if d.id != fn.ret_slot and d.layout.has_rc}

    def fail(msg: str) -> None:
        raise InternalError(f"MIR verifier ({fn.name}): {msg}")

    def require_owned(owned: set[int], lid: int) -> None:
        if lid in owning and lid not in owned:
            fail(f"use/drop of unowned local {lid} ({fn.locals[lid].name})")

    def consume(owned: set[int], lid: int) -> None:
        if lid in owning:
            require_owned(owned, lid)
            owned.remove(lid)

    def produce(owned: set[int], lid: int | None) -> None:
        if lid is not None and lid in owning:
            if lid in owned:
                fail(f"overwriting owned local {lid} ({fn.locals[lid].name})")
            owned.add(lid)

    def walk(
        stmts: tuple[mir.Stmt, ...],
        owned: set[int],
        outer_raw: dict[int, frozenset[int]],
    ) -> tuple[set[int] | None, dict[int, frozenset[int]], set[int]]:
        cur = set(owned)
        raw_owners = dict(outer_raw)
        defined: set[int] = set()
        for stmt in stmts:
            for u in all_uses(stmt):
                for owner in raw_owners.get(u, ()):
                    require_owned(cur, owner)
            d_stmt = def_of(stmt)
            if d_stmt is not None:
                defined.add(d_stmt)
            match stmt:
                case mir.ConstBytes(dst=d):
                    produce(cur, d)
                case mir.ConstScalar(dst=d) | mir.InitBytes(dst=d):
                    produce(cur, d)
                case mir.Move(dst=d, src=s):
                    consume(cur, s)
                    produce(cur, d)
                    if s in raw_owners:
                        raw_owners[d] = raw_owners[s]
                case mir.Dup(dst=d, src=s):
                    require_owned(cur, s)
                    produce(cur, d)
                case mir.Drop(local=s):
                    if s not in owning:
                        fail(f"Drop on non-owning local {s}")
                    consume(cur, s)
                case mir.Unary(dst=d) | mir.Binary(dst=d) | mir.Convert(dst=d):
                    produce(cur, d)
                case mir.LoadTag(dst=d, src=s) | mir.SpanLen(dst=d, src=s):
                    require_owned(cur, s)
                    produce(cur, d)
                case mir.SpanRaw(dst=d, src=s):
                    require_owned(cur, s)
                    produce(cur, d)
                    if s in owning:
                        raw_owners[d] = frozenset((s,))
                case mir.Project(dst=d, src=s) | mir.LoadArc(dst=d, src=s):
                    require_owned(cur, s)
                    produce(cur, d)
                case mir.IndexLoad(dst=d, src=s):
                    if s is not None:
                        require_owned(cur, s)
                    produce(cur, d)
                case mir.Assemble(dst=d, fields=fields):
                    for _, src in fields:
                        consume(cur, src)
                    produce(cur, d)
                case mir.AllocArc(dst=d, src=s) | mir.ArrayToSpan(dst=d, src=s):
                    if s is not None:
                        consume(cur, s)
                    produce(cur, d)
                case mir.SpanAlloc(dst=d, fill=f):
                    if f is not None:
                        require_owned(cur, f)
                    produce(cur, d)
                case mir.SpanSubspan(dst=d, src=s):
                    consume(cur, s)
                    produce(cur, d)
                case mir.SpanSet(dst=d, src=s, value=v):
                    consume(cur, s)
                    if v is not None:
                        consume(cur, v)
                    produce(cur, d)
                case mir.Call(dst=d, callee=callee, args=args, live_rc=live_rc):
                    if callee in extern_names:
                        for a in args:
                            require_owned(cur, a)
                        expected_live = frozenset(cur)
                    else:
                        for a in args:
                            consume(cur, a)
                        expected_live = frozenset(cur)
                    if frozenset(live_rc) != expected_live:
                        fail(
                            f"Call({callee}) live_rc={live_rc} != live={sorted(expected_live)}"
                        )
                    if callee in never_callees:
                        return None, raw_owners, defined
                    produce(cur, d)
                case mir.TailCall(callee=callee, args=args):
                    if callee in extern_names:
                        fail(f"TailCall to extern {callee}")
                    for a in args:
                        consume(cur, a)
                    if cur:
                        fail(
                            f"leaked owned locals before TailCall({callee}): {sorted(cur)}"
                        )
                    return None, raw_owners, defined
                case mir.Await(
                    dst=d,
                    callee=callee,
                    args=args,
                    live_rc=live_rc,
                    returns_never=rn,
                ):
                    for a in args:
                        consume(cur, a)
                    expected_live = frozenset(cur)
                    if frozenset(live_rc) != expected_live:
                        fail(
                            f"Await({callee}) live_rc={live_rc} != live={sorted(expected_live)}"
                        )
                    if rn:
                        return None, raw_owners, defined
                    produce(cur, d)
                case mir.TaskStart(dst=d, body=b):
                    if b is not None:
                        consume(cur, b)
                    produce(cur, d)
                case mir.TaskRun(task=t, live_rc=live_rc):
                    consume(cur, t)
                    expected_live = frozenset(cur)
                    if frozenset(live_rc) != expected_live:
                        fail(
                            f"TaskRun live_rc={live_rc} != live={sorted(expected_live)}"
                        )
                case mir.ContResume(cont=c, value=v, live_rc=live_rc):
                    consume(cur, c)
                    if v is not None:
                        consume(cur, v)
                    expected_live = frozenset(cur)
                    if frozenset(live_rc) != expected_live:
                        fail(
                            f"ContResume live_rc={live_rc} != live={sorted(expected_live)}"
                        )
                case mir.ContBind(dst=d, cont=c, value=v):
                    consume(cur, c)
                    if v is not None:
                        consume(cur, v)
                    produce(cur, d)
                case mir.If(then=yes, otherwise=no):
                    pre_if = frozenset(cur)
                    yes_out, yes_raw, yes_def = walk(yes, cur, raw_owners)
                    no_out, no_raw, no_def = walk(no, cur, raw_owners)
                    if yes_out is None and no_out is None:
                        return None, raw_owners, defined
                    for k in yes_def | no_def:
                        ext = (
                            (yes_raw.get(k, frozenset()) - yes_def)
                            | (no_raw.get(k, frozenset()) - no_def)
                        ) & pre_if
                        if ext:
                            raw_owners[k] = ext
                        defined.add(k)
                    if yes_out is None:
                        assert no_out is not None
                        cur = no_out
                    elif no_out is None:
                        cur = yes_out
                    elif yes_out != no_out:
                        fail(
                            f"branch ownership mismatch: then={sorted(yes_out)},"
                            f" else={sorted(no_out)}"
                        )
                    else:
                        cur = yes_out
                case mir.Return(value=v):
                    if v is not None:
                        consume(cur, v)
                    if cur:
                        fail(f"leaked owned locals on return: {sorted(cur)}")
                    return None, raw_owners, defined
                case mir.Unreachable():
                    return None, raw_owners, defined
        return cur, raw_owners, defined

    initial = {p for p in fn.param_locals if p in owning}
    end, _, _ = walk(fn.body, initial, {})
    if end is not None and end:
        fail(f"leaked owned locals at fallthrough: {sorted(end)}")
