"""Perceus ownership insertion, tail-call promotion, and static MIR verification.

Reads raw value-level ANF `mir.Program` (no RC ops) and produces a verified
`mir.Program` with exact move-by-default semantics, eager drops on branch entry
and before calls, duplicate-operand `Dup`, `TailCall` promotion, and per-call
`live_rc` sets (for Phase 4 forced-unwind landing pads).
"""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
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
    borrowed = compute_borrowed_params(program, extern_names, tailcc_shapes)
    transformed = tuple(
        FnPerceus(
            fn,
            extern_names,
            never_callees,
            tailcc_shapes,
            program.boxes,
            borrowed,
        ).run()
        for fn in program.functions
    )
    transformed = specialize_trmc(transformed, never_callees, program.boxes)
    result = replace(program, functions=transformed)
    verify(result)
    return result


def verify(program: mir.Program) -> None:
    """Statically verify Perceus ownership balance on every path of every MIR function."""
    extern_names = frozenset(e.name for e in program.externs)
    never_callees = frozenset(
        f.name for f in program.functions if f.returns_never
    ) | frozenset(e.name for e in program.externs if e.returns_never)
    borrowed_by_fn = {
        fn.name: frozenset(
            idx for idx, pid in enumerate(fn.param_locals) if pid in fn.borrowed_params
        )
        for fn in program.functions
    }
    for fn in program.functions:
        verify_function(fn, extern_names, never_callees, borrowed_by_fn)


#
# 2-fact backward Perceus transformation and TailCall promotion
#


type RetShape = tuple[str, mir.ValType | None]


def ret_shape(fn: mir.Function) -> RetShape:
    if fn.ret_slot is not None:
        return ("slot", None)
    return ("scalar", fn.result_scalar)


def owning_locals(
    fn: mir.Function, borrowed_lids: AbstractSet[int] = frozenset()
) -> set[int]:
    return {
        d.id
        for d in fn.locals
        if d.id != fn.ret_slot and d.layout.has_rc and d.id not in borrowed_lids
    }


def stmt_diverges(stmt: mir.Stmt, never_callees: frozenset[str]) -> bool:
    return (isinstance(stmt, mir.Call) and stmt.callee in never_callees) or (
        isinstance(stmt, mir.Await) and stmt.returns_never
    )


def box_size_key(boxes: tuple[mir.BoxDesc, ...], box_id: int) -> tuple[int, int]:
    desc = boxes[box_id]
    return (desc.header, desc.payload.size)


def has_inline_drop(plan: mir.RcPlan | None) -> bool:
    """True when `plan` contains an inline `Drop` impl (whose copy/drop count is observable)."""
    match plan:
        case mir.RcDrop():
            return True
        case mir.RcFields(fields=fields):
            return any(has_inline_drop(c) for _, c in fields)
        case mir.RcArray(element=elem):
            return has_inline_drop(elem)
        case mir.RcCases(cases=cases):
            return any(has_inline_drop(c) for _, c in cases)
        case _:
            return False


@dataclass
class FnPerceus:
    fn: mir.Function
    extern_names: frozenset[str]
    never_callees: frozenset[str]
    tailcc_shapes: dict[str, RetShape]
    boxes: tuple[mir.BoxDesc, ...]
    borrowed: dict[str, frozenset[int]]
    locals: list[mir.LocalDecl] = field(init=False)
    borrowed_lids: tuple[int, ...] = field(init=False)
    owning: set[int] = field(init=False)

    def __post_init__(self) -> None:
        self.locals = list(self.fn.locals)
        b_indices = self.borrowed.get(self.fn.name, frozenset())
        self.borrowed_lids = tuple(
            pid for idx, pid in enumerate(self.fn.param_locals) if idx in b_indices
        )
        self.owning = owning_locals(self.fn, frozenset(self.borrowed_lids))

    def run(self) -> mir.Function:
        body, live_entry = self._transform_block(self.fn.body, frozenset(), {})
        # Unused owning parameters are dropped eagerly at function entry.
        entry_drops: list[mir.Stmt] = [
            mir.Drop(pid)
            for pid in self.fn.param_locals
            if pid in self.owning and pid not in live_entry
        ]
        full_body = tuple(entry_drops) + body
        reused, _ = self._pair_reuse(full_body, [])
        reused, _ = self._finalize_reuse(reused, frozenset())
        promoted = (
            self._promote_tail_calls(reused) if self.fn.export is None else reused
        )
        return replace(
            self.fn,
            locals=tuple(self.locals),
            body=promoted,
            borrowed_params=self.borrowed_lids,
        )

    def _fresh_dup(self, src: int) -> int:
        decl = self.locals[src]
        lid = len(self.locals)
        self.locals.append(mir.LocalDecl(lid, "$dup", decl.storage, decl.layout))
        self.owning.add(lid)
        return lid

    def _fresh_reuse(self, box_id: int) -> int:
        lid = len(self.locals)
        lay = mir.Layout(mir.PTR_SIZE, mir.PTR_SIZE, "ptr", rc=mir.RcReuse(box_id))
        self.locals.append(mir.LocalDecl(lid, "$reuse", "scalar", lay))
        self.owning.add(lid)
        return lid

    def _pair_reuse(
        self,
        stmts: tuple[mir.Stmt, ...],
        avail: list[tuple[int, tuple[int, int]]],
    ) -> tuple[tuple[mir.Stmt, ...], set[int]]:
        """Fuse `(LoadArc, Drop)` into `TakeArc` and pair tokens with matching `AllocArc`."""
        out: list[mir.Stmt] = []
        used: set[int] = set()
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            if (
                i + 1 < len(stmts)
                and isinstance(stmt, mir.LoadArc)
                and stmt.dst is not None
                and not has_inline_drop(self.boxes[stmt.box_id].payload.rc)
            ):
                nxt = stmts[i + 1]
                if isinstance(nxt, mir.Drop) and nxt.local == stmt.src:
                    tok = self._fresh_reuse(stmt.box_id)
                    out.append(mir.TakeArc(stmt.dst, tok, stmt.src, stmt.box_id))
                    avail.append((tok, box_size_key(self.boxes, stmt.box_id)))
                    i += 2
                    continue
            match stmt:
                case mir.AllocArc(reuse=None, box_id=bid):
                    key = box_size_key(self.boxes, bid)
                    matched: int | None = None
                    for idx in range(len(avail) - 1, -1, -1):
                        if avail[idx][1] == key:
                            matched = avail.pop(idx)[0]
                            break
                    if matched is not None:
                        used.add(matched)
                        out.append(replace(stmt, reuse=matched))
                    else:
                        out.append(stmt)
                case mir.If(cond=cond, then=yes, otherwise=no):
                    yes_out, yes_used = self._pair_reuse(yes, list(avail))
                    no_out, no_used = self._pair_reuse(no, list(avail))
                    branch_used = yes_used | no_used
                    if branch_used:
                        avail[:] = [
                            item for item in avail if item[0] not in branch_used
                        ]
                        used.update(branch_used)
                    out.append(mir.If(cond, yes_out, no_out))
                case _:
                    out.append(stmt)
            i += 1
        return tuple(out), used

    def _finalize_reuse(
        self, stmts: tuple[mir.Stmt, ...], live_out: frozenset[int]
    ) -> tuple[tuple[mir.Stmt, ...], frozenset[int]]:
        """Drop unused reuse tokens on branch entry, prune unconsumed tokens, and update `live_rc`."""
        live: set[int] = set(live_out)
        rev: list[mir.Stmt] = []
        for stmt in reversed(stmts):
            match stmt:
                case mir.Unreachable() | mir.Return():
                    live.clear()
                    rev.append(stmt)
                case mir.If(cond=cond, then=yes, otherwise=no):
                    after = frozenset(live)
                    yes_out, live_yes = self._finalize_reuse(yes, after)
                    no_out, live_no = self._finalize_reuse(no, after)
                    dead_yes = sorted(live_no - live_yes)
                    if dead_yes:
                        yes_out = (*(mir.Drop(t) for t in dead_yes), *yes_out)
                    dead_no = sorted(live_yes - live_no)
                    if dead_no:
                        no_out = (*(mir.Drop(t) for t in dead_no), *no_out)
                    rev.append(mir.If(cond, yes_out, no_out))
                    live = set(live_yes | live_no)
                case mir.TakeArc(token=tok):
                    if tok is not None and tok in live:
                        live.discard(tok)
                        rev.append(stmt)
                    else:
                        rev.append(replace(stmt, token=None))
                case mir.AllocArc(reuse=tok) if tok is not None:
                    live.add(tok)
                    rev.append(stmt)
                case mir.Call() | mir.Await() | mir.TaskRun() | mir.ContResume():
                    if stmt_diverges(stmt, self.never_callees):
                        live.clear()
                    if live:
                        rev.append(
                            replace(
                                stmt,
                                live_rc=tuple(sorted((*stmt.live_rc, *live))),
                            )
                        )
                    else:
                        rev.append(stmt)
                case _:
                    rev.append(stmt)
        rev.reverse()
        return tuple(rev), frozenset(live)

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
        diverges = stmt_diverges(stmt, self.never_callees)
        dst = def_of(stmt)
        if diverges:
            live.clear()
        else:
            if dst is not None and dst in self.owning and dst not in live:
                rev.append(mir.Drop(dst))
            if dst is not None:
                live.discard(dst)

        borrows = list(borrow_uses(stmt, self.extern_names, self.owning, self.borrowed))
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
        ops = owned_uses(stmt, self.extern_names, self.owning, self.borrowed)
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
        rewritten = replace_owned_uses(stmt, self.owning, replacements, self.borrowed)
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
# TCO- and reuse-preserving borrowing / lending analysis
#


def compute_borrowed_params(
    program: mir.Program,
    extern_names: frozenset[str],
    tailcc_shapes: dict[str, RetShape],
) -> dict[str, frozenset[int]]:
    """Compute greatest fixed point of read-only borrowed parameter indices per internal function."""
    pinned: set[str] = set()
    for b in program.boxes:
        collect_rc_drop_fns(b.payload.rc, pinned)
    for sb in program.span_bufs:
        collect_rc_drop_fns(sb.element.rc, pinned)
    for fn in program.functions:
        if fn.export is not None:
            pinned.add(fn.name)
        collect_rc_drop_fns(fn.result_rc, pinned)
        for decl in fn.locals:
            collect_rc_drop_fns(decl.layout.rc, pinned)
        for stmt in iter_stmts(fn.body):
            match stmt:
                case mir.TaskStart(entry_fn=ef):
                    pinned.add(ef)
                case mir.Await(callee=callee):
                    pinned.add(callee)
                case _:
                    pass

    borrowed: dict[str, set[int]] = {}
    all_stmts_by_fn: dict[str, list[mir.Stmt]] = {}
    tail_calls_by_fn: dict[str, list[mir.Call]] = {}

    for fn in program.functions:
        stmts = iter_stmts(fn.body)
        all_stmts_by_fn[fn.name] = stmts
        tail_calls_by_fn[fn.name] = (
            tail_calls_in(fn.body, fn.ret_slot) if fn.export is None else []
        )
        if fn.name in pinned:
            continue
        alloc_keys = {
            box_size_key(program.boxes, stmt.box_id)
            for stmt in stmts
            if isinstance(stmt, mir.AllocArc)
        }
        cand: set[int] = set()
        for idx, pid in enumerate(fn.param_locals):
            lay = fn.locals[pid].layout
            if not lay.has_rc:
                continue
            # Keep `Arc<T>` parameters owned when the function allocates the same box size
            # so `TakeArc` in-place reuse can fire.
            if (
                isinstance(lay.rc, mir.RcArc)
                and not lay.rc.nullable
                and box_size_key(program.boxes, lay.rc.box_id) in alloc_keys
            ):
                continue
            cand.add(idx)
        if cand:
            borrowed[fn.name] = cand

    changed = True
    while changed:
        changed = False
        for fn in program.functions:
            fn_borrowed = borrowed.get(fn.name)
            fn_b_lids = (
                {fn.param_locals[i] for i in fn_borrowed}
                if fn_borrowed
                else frozenset[int]()
            )
            lid_to_idx = (
                {fn.param_locals[i]: i for i in fn_borrowed} if fn_borrowed else {}
            )
            if fn_borrowed:
                fn_b_set = set(fn_b_lids)
                for stmt in all_stmts_by_fn[fn.name]:
                    match stmt:
                        case mir.Move(src=s):
                            non_borrow: tuple[int, ...] = (s,)
                        case mir.Return(value=v):
                            non_borrow = (v,) if v is not None else ()
                        case _:
                            non_borrow = owned_uses(
                                stmt, extern_names, fn_b_set, borrowed
                            )
                    for u in non_borrow:
                        idx = lid_to_idx.get(u)
                        if idx is not None and idx in fn_borrowed:
                            fn_borrowed.remove(idx)
                            changed = True
            # Preserve TCO: never borrow a callee parameter if any tail call passes
            # an owned local (not a borrowed parameter of the caller) to it.
            fn_shape = tailcc_shapes.get(fn.name)
            if fn_shape is not None:
                for tc in tail_calls_by_fn[fn.name]:
                    if tailcc_shapes.get(tc.callee) != fn_shape:
                        continue
                    callee_b = borrowed.get(tc.callee)
                    if not callee_b:
                        continue
                    for j, arg in enumerate(tc.args):
                        if (
                            j in callee_b
                            and arg not in fn_b_lids
                            and fn.locals[arg].layout.has_rc
                        ):
                            callee_b.remove(j)
                            changed = True

    return {name: frozenset(idxs) for name, idxs in borrowed.items() if idxs}


def collect_rc_drop_fns(plan: mir.RcPlan | None, out: set[str]) -> None:
    match plan:
        case mir.RcDrop(drop_fn=name, inner=inner):
            out.add(name)
            collect_rc_drop_fns(inner, out)
        case mir.RcFields(fields=fields):
            for _, child in fields:
                collect_rc_drop_fns(child, out)
        case mir.RcArray(element=elem):
            collect_rc_drop_fns(elem, out)
        case mir.RcCases(cases=cases):
            for _, child in cases:
                collect_rc_drop_fns(child, out)
        case _:
            pass


def iter_stmts(stmts: tuple[mir.Stmt, ...]) -> list[mir.Stmt]:
    out: list[mir.Stmt] = []
    for stmt in stmts:
        out.append(stmt)
        if isinstance(stmt, mir.If):
            out.extend(iter_stmts(stmt.then))
            out.extend(iter_stmts(stmt.otherwise))
    return out


def tail_calls_in(
    stmts: tuple[mir.Stmt, ...],
    ret_slot: int | None,
    target: int | None = None,
    *,
    in_tail: bool = False,
) -> list[mir.Call]:
    if not stmts:
        return []
    last = stmts[-1]
    if isinstance(last, mir.Return):
        ret_target = ret_slot if ret_slot is not None else last.value
        return tail_calls_in(stmts[:-1], ret_slot, ret_target, in_tail=True)
    if not in_tail:
        return []
    if isinstance(last, mir.If):
        return tail_calls_in(last.then, ret_slot, target, in_tail=True) + tail_calls_in(
            last.otherwise, ret_slot, target, in_tail=True
        )
    if isinstance(last, mir.Call) and last.dst == target:
        return [last]
    if isinstance(last, mir.Move) and last.dst == target:
        return tail_calls_in(stmts[:-1], ret_slot, last.src, in_tail=True)
    return []


#
# Box-last-field TRMC (`into=True` specialization)
#


def specialize_trmc(
    functions: tuple[mir.Function, ...],
    never_callees: frozenset[str],
    boxes: tuple[mir.BoxDesc, ...],
) -> tuple[mir.Function, ...]:
    """Generate `$into` TRMC variants for recursive `Arc<T>`-returning tail-constructor functions."""
    eligible: dict[str, int] = {}
    for fn in functions:
        bid = trmc_box_id(fn, boxes)
        if bid is not None:
            eligible[fn.name] = bid
    if not eligible:
        return functions

    by_name = {fn.name: fn for fn in functions}
    # Discover eligible functions with TRMC tail-constructor edges or tail-call edges.
    trmc_edges: dict[str, set[str]] = {}
    all_edges: dict[str, set[str]] = {}
    for name, bid in eligible.items():
        fn = by_name[name]
        owning = owning_locals(fn, frozenset(fn.borrowed_params))
        hits = has_trmc_site(fn, fn.body, None, bid, eligible, owning, {}, in_tail=True)
        if hits:
            trmc_edges[name] = hits
        tc_hits = {
            s.callee
            for s in iter_stmts(fn.body)
            if isinstance(s, mir.TailCall) and eligible.get(s.callee) == bid
        }
        edges = hits | tc_hits
        if edges:
            all_edges[name] = edges
    if not trmc_edges:
        return functions

    # Restrict specialization to functions participating in a cycle containing at least
    # one TRMC edge (avoids generating `$into` variants for one-shot non-recursive wrappers).
    def reaches(start: str, target: str) -> bool:
        seen: set[str] = set()
        stack = list(all_edges.get(start, ()))
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur not in seen:
                seen.add(cur)
                stack.extend(all_edges.get(cur, ()))
        return False

    trmc_fns: dict[str, int] = {}
    for src, targets in trmc_edges.items():
        for dst in targets:
            if dst == src or reaches(dst, src):
                trmc_fns[src] = eligible[src]
                trmc_fns[dst] = eligible[dst]
    # Close transitively along cycle edges so every node on a TRMC cycle has `$into`.
    changed = True
    while changed:
        changed = False
        for name in list(trmc_fns):
            for nxt in all_edges.get(name, ()):
                if nxt not in trmc_fns and reaches(nxt, name):
                    trmc_fns[nxt] = eligible[nxt]
                    changed = True
    if not trmc_fns:
        return functions

    out: list[mir.Function] = []
    extra: list[mir.Function] = []
    for fn in functions:
        if fn.name not in trmc_fns:
            out.append(fn)
            continue
        wrapper, into_fn = build_trmc_pair(
            fn, trmc_fns[fn.name], trmc_fns, never_callees
        )
        out.append(wrapper)
        extra.append(into_fn)
    return tuple(out + extra)


def build_trmc_pair(
    fn: mir.Function,
    box_id: int,
    trmc_fns: dict[str, int],
    never_callees: frozenset[str],
) -> tuple[mir.Function, mir.Function]:
    """Split `fn` into an unwind-safe wrapper and an O(1)-stack `fn$into(out_ptr, ...)`."""
    into_name = f"{fn.name}$into"
    locals_list = list(fn.locals)
    b_set = frozenset(fn.borrowed_params)
    owning = owning_locals(fn, b_set)
    ptr_layout = mir.Layout(mir.PTR_SIZE, mir.PTR_SIZE, "ptr")
    out_ptr = len(locals_list)
    locals_list.append(mir.LocalDecl(out_ptr, "$out_ptr", "scalar", ptr_layout))

    def fresh_ptr() -> int:
        lid = len(locals_list)
        locals_list.append(mir.LocalDecl(lid, "$hole", "scalar", ptr_layout))
        return lid

    def fresh_res() -> int:
        assert fn.result_rc is not None
        lid = len(locals_list)
        lay = mir.Layout(mir.PTR_SIZE, mir.PTR_SIZE, "ptr", rc=fn.result_rc)
        locals_list.append(mir.LocalDecl(lid, "$trmc_res", "scalar", lay))
        owning.add(lid)
        return lid

    def rewrite_tail(
        stmts: tuple[mir.Stmt, ...],
        target: int | None,
        raw_owners: dict[int, frozenset[int]],
        *,
        in_tail: bool,
        emit_store: bool,
    ) -> tuple[mir.Stmt, ...]:
        if not stmts:
            if emit_store and target is not None:
                return (mir.StoreArc(out_ptr, target), mir.Return(None))
            return stmts
        last = stmts[-1]
        if isinstance(last, mir.Return):
            assert last.value is not None
            return rewrite_tail(
                stmts[:-1],
                last.value,
                raw_owners,
                in_tail=True,
                emit_store=True,
            )
        if not in_tail:
            return stmts
        if isinstance(last, mir.If):
            raw_before, _ = scan_raw_owners(stmts[:-1], raw_owners, owning)
            yes = rewrite_tail(
                last.then, target, raw_before, in_tail=True, emit_store=emit_store
            )
            no = rewrite_tail(
                last.otherwise, target, raw_before, in_tail=True, emit_store=emit_store
            )
            return (*stmts[:-1], mir.If(last.cond, yes, no))
        if isinstance(last, mir.TailCall):
            if trmc_fns.get(last.callee) == box_id:
                return (
                    *stmts[:-1],
                    mir.TailCall(f"{last.callee}$into", (out_ptr, *last.args)),
                )
            tmp = fresh_res()
            return (
                *stmts[:-1],
                mir.Call(tmp, last.callee, last.args, live_rc=()),
                mir.StoreArc(out_ptr, tmp),
                mir.Return(None),
            )
        if isinstance(last, mir.Unreachable) or stmt_diverges(last, never_callees):
            return stmts
        if isinstance(last, mir.Move) and target is not None and last.dst == target:
            return rewrite_tail(
                stmts[:-1],
                last.src,
                raw_owners,
                in_tail=True,
                emit_store=emit_store,
            )
        if target is not None and len(stmts) >= 3:
            raw_before, _ = scan_raw_owners(stmts[:-3], raw_owners, owning)
            matched = match_trmc_site(
                fn, stmts, target, box_id, trmc_fns, owning, raw_before
            )
            if matched is not None:
                call, tag, other_fields, hole_off, tok = matched
                next_out = fresh_ptr()
                return (
                    *stmts[:-3],
                    mir.WriteArcHole(
                        next_out, out_ptr, box_id, tag, other_fields, hole_off, tok
                    ),
                    mir.TailCall(f"{call.callee}$into", (next_out, *call.args)),
                )
        if emit_store and target is not None:
            return (*stmts, mir.StoreArc(out_ptr, target), mir.Return(None))
        return stmts

    into_body = rewrite_tail(fn.body, None, {}, in_tail=True, emit_store=False)
    into_fn = mir.Function(
        name=into_name,
        locals=tuple(locals_list),
        param_locals=(out_ptr, *fn.param_locals),
        ret_slot=None,
        result_scalar=None,
        body=into_body,
        export=None,
        returns_never=False,
        result_rc=None,
        noa=fn.noa,
        borrowed_params=fn.borrowed_params,
    )

    # Compact wrapper `fn(params) -> Arc<T>` calling `CallInto(res, fn$into, params)`.
    w_locals: list[mir.LocalDecl] = []
    w_params: list[int] = []
    w_borrowed: list[int] = []
    for idx, pid in enumerate(fn.param_locals):
        orig = fn.locals[pid]
        w_locals.append(mir.LocalDecl(idx, orig.name, orig.storage, orig.layout))
        w_params.append(idx)
        if pid in b_set:
            w_borrowed.append(idx)
    res_lid = len(w_locals)
    assert fn.result_rc is not None
    w_locals.append(
        mir.LocalDecl(
            res_lid,
            "$res",
            "scalar",
            mir.Layout(mir.PTR_SIZE, mir.PTR_SIZE, "ptr", rc=fn.result_rc),
        )
    )
    wrapper = replace(
        fn,
        locals=tuple(w_locals),
        param_locals=tuple(w_params),
        borrowed_params=tuple(w_borrowed),
        body=(
            mir.CallInto(res_lid, into_name, tuple(w_params), live_rc=()),
            mir.Return(res_lid),
        ),
    )
    return wrapper, into_fn


def has_trmc_site(
    fn: mir.Function,
    stmts: tuple[mir.Stmt, ...],
    target: int | None,
    box_id: int,
    eligible: dict[str, int],
    owning: set[int],
    raw_owners: dict[int, frozenset[int]],
    *,
    in_tail: bool = False,
) -> set[str]:
    """Return TRMC callee names used in box-last-field tail constructor positions."""
    if not stmts:
        return set()
    last = stmts[-1]
    if isinstance(last, mir.Return):
        if last.value is None:
            return set()
        return has_trmc_site(
            fn,
            stmts[:-1],
            last.value,
            box_id,
            eligible,
            owning,
            raw_owners,
            in_tail=True,
        )
    if not in_tail:
        return set()
    if isinstance(last, mir.If):
        raw_before, _ = scan_raw_owners(stmts[:-1], raw_owners, owning)
        return has_trmc_site(
            fn, last.then, target, box_id, eligible, owning, raw_before, in_tail=True
        ) | has_trmc_site(
            fn,
            last.otherwise,
            target,
            box_id,
            eligible,
            owning,
            raw_before,
            in_tail=True,
        )
    if target is None:
        return set()
    if isinstance(last, mir.Move) and last.dst == target:
        return has_trmc_site(
            fn,
            stmts[:-1],
            last.src,
            box_id,
            eligible,
            owning,
            raw_owners,
            in_tail=True,
        )
    if len(stmts) < 3:
        return set()
    raw_before, _ = scan_raw_owners(stmts[:-3], raw_owners, owning)
    matched = match_trmc_site(fn, stmts, target, box_id, eligible, owning, raw_before)
    return {matched[0].callee} if matched is not None else set()


def match_trmc_site(
    fn: mir.Function,
    stmts: tuple[mir.Stmt, ...],
    target: int,
    box_id: int,
    eligible: dict[str, int],
    owning: set[int],
    raw_owners: dict[int, frozenset[int]],
) -> (
    tuple[
        mir.Call,
        int | None,
        tuple[tuple[int, int], ...],
        int,
        int | None,
    ]
    | None
):
    """Match trailing `(Call, Assemble, AllocArc)` forming a TRMC constructor into `target`."""
    if len(stmts) < 3:
        return None
    call, asm, alloc = stmts[-3], stmts[-2], stmts[-1]
    if not (
        isinstance(call, mir.Call)
        and isinstance(asm, mir.Assemble)
        and isinstance(alloc, mir.AllocArc)
    ):
        return None
    if (
        call.dst is None
        or eligible.get(call.callee) != box_id
        or alloc.dst != target
        or alloc.src != asm.dst
        or alloc.box_id != box_id
        or fn.locals[asm.dst].layout.nullable_null_tag is not None
        or fn.locals[call.dst].layout.rc != fn.result_rc
    ):
        return None
    hole_hits = [(off, src) for off, src in asm.fields if src == call.dst]
    if len(hole_hits) != 1:
        return None
    hole_off = hole_hits[0][0]
    other_fields = tuple((off, src) for off, src in asm.fields if src != call.dst)
    other_owned = [src for _, src in other_fields if src in owning]
    if len(other_owned) != len(set(other_owned)):
        return None
    if alloc.reuse is not None and alloc.reuse in other_owned:
        return None
    consumed = set(other_owned)
    if alloc.reuse is not None:
        consumed.add(alloc.reuse)
    if set(call.live_rc) != consumed:
        return None
    if asm.dst in call.args or call.dst in call.args:
        return None
    for a in call.args:
        if a in consumed or raw_owners.get(a, frozenset()) & consumed:
            return None
    return call, asm.tag, other_fields, hole_off, alloc.reuse


def trmc_box_id(fn: mir.Function, boxes: tuple[mir.BoxDesc, ...]) -> int | None:
    if (
        fn.export is None
        and not fn.returns_never
        and fn.ret_slot is None
        and isinstance(fn.result_rc, mir.RcArc)
        and not fn.result_rc.nullable
        and not isinstance(boxes[fn.result_rc.box_id].payload.rc, mir.RcDrop)
    ):
        return fn.result_rc.box_id
    return None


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
            | mir.ConstArc(dst=d)
            | mir.InitBytes(dst=d)
            | mir.Move(dst=d)
            | mir.Dup(dst=d)
            | mir.Unary(dst=d)
            | mir.Binary(dst=d)
            | mir.Convert(dst=d)
            | mir.LoadTag(dst=d)
            | mir.Assemble(dst=d)
            | mir.AllocArc(dst=d)
            | mir.TakeArc(dst=d)
            | mir.WriteArcHole(next_out=d)
            | mir.CallInto(dst=d)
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
            | mir.StoreArc()
            | mir.TaskRun()
            | mir.ContResume()
            | mir.If()
            | mir.Return()
            | mir.Unreachable()
        ):
            return None


def all_uses(stmt: mir.Stmt) -> tuple[int, ...]:
    match stmt:
        case (
            mir.Call(args=args)
            | mir.TailCall(args=args)
            | mir.CallInto(args=args)
            | mir.Await(args=args)
        ):
            return args
        case mir.WriteArcHole(out_ptr=p, fields=fields, reuse=r):
            f_srcs = tuple(src for _, src in fields)
            return (p, *f_srcs, r) if r is not None else (p, *f_srcs)
        case mir.StoreArc(out_ptr=p, src=s):
            return (p, s)
        case mir.TaskStart(body=b, stack_size=s):
            return (b, s) if b is not None else (s,)
        case mir.TaskRun(task=t):
            return (t,)
        case mir.ContResume(cont=c, value=v) | mir.ContBind(cont=c, value=v):
            return (c, v) if v is not None else (c,)
        case mir.Assemble(fields=fields):
            return tuple(src for _, src in fields)
        case mir.AllocArc(src=s, reuse=r):
            items_a = [x for x in (s, r) if x is not None]
            return tuple(items_a)
        case mir.TakeArc(src=s):
            return (s,)
        case mir.ArrayToSpan(src=s) | mir.SpanAlloc(fill=s):
            return (s,) if s is not None else ()
        case mir.SpanSubspan(src=s, start=st, length=ln):
            return (s, st, ln)
        case mir.SpanSet(src=s, index=ix, value=v):
            return (s, ix, v) if v is not None else (s, ix)
        case mir.Unary(operand=s) | mir.Convert(operand=s):
            return (s,)
        case mir.Binary(left=a, right=b):
            return (a, b)
        case _:
            return ()


def borrow_uses(
    stmt: mir.Stmt,
    extern_names: frozenset[str],
    owning: set[int],
    borrowed: Mapping[str, AbstractSet[int]],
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
        case mir.Call(callee=callee, args=args):
            if callee in extern_names:
                return tuple(a for a in args if a in owning)
            callee_b = borrowed.get(callee)
            if callee_b:
                return tuple(
                    a for idx, a in enumerate(args) if idx in callee_b and a in owning
                )
            return ()
        case _:
            return ()


def owned_uses(
    stmt: mir.Stmt,
    extern_names: frozenset[str],
    owning: set[int],
    borrowed: Mapping[str, AbstractSet[int]],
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
            callee_b = borrowed.get(callee, frozenset())
            return tuple(
                a for idx, a in enumerate(args) if idx not in callee_b and a in owning
            )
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
    args: tuple[int, ...],
    owning: set[int],
    replacements: dict[int, int],
    *,
    skip: AbstractSet[int] = frozenset(),
) -> tuple[int, ...]:
    idx = 0
    out: list[int] = []
    for pos, a in enumerate(args):
        if pos not in skip and a in owning:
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
    stmt: mir.Stmt,
    owning: set[int],
    replacements: dict[int, int],
    borrowed: Mapping[str, AbstractSet[int]],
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
                d,
                callee,
                replace_owned_seq(
                    args, owning, replacements, skip=borrowed.get(callee, frozenset())
                ),
                live_rc,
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
    borrowed_by_fn: dict[str, frozenset[int]],
) -> None:
    borrowed_lids = frozenset(fn.borrowed_params)
    owning = owning_locals(fn, borrowed_lids)

    def fail(msg: str) -> None:
        raise InternalError(f"MIR verifier ({fn.name}): {msg}")

    def require_owned(owned: set[int], lid: int) -> None:
        if lid in owning and lid not in owned:
            fail(f"use/drop of unowned local {lid} ({fn.locals[lid].name})")

    def consume(owned: set[int], lid: int) -> None:
        if lid in borrowed_lids:
            fail(f"cannot consume borrowed parameter {lid} ({fn.locals[lid].name})")
        if lid in owning:
            require_owned(owned, lid)
            owned.remove(lid)

    def produce(owned: set[int], lid: int | None) -> None:
        if lid is not None and lid in owning:
            if lid in owned:
                fail(f"overwriting owned local {lid} ({fn.locals[lid].name})")
            owned.add(lid)

    def check_call_args(
        owned: set[int],
        args: tuple[int, ...],
        callee_b: frozenset[int],
        *,
        shift: int = 0,
    ) -> None:
        # Consume owned args first, then verify borrowed args remain live (forbids aliasing).
        for idx, a in enumerate(args):
            if (idx + shift) not in callee_b:
                consume(owned, a)
        for idx, a in enumerate(args):
            if (idx + shift) in callee_b:
                require_owned(owned, a)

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
                case mir.ConstBytes(dst=d) | mir.ConstArc(dst=d):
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
                case mir.AllocArc(dst=d, src=s, reuse=tok):
                    if s is not None:
                        consume(cur, s)
                    if tok is not None:
                        consume(cur, tok)
                    produce(cur, d)
                case mir.TakeArc(dst=d, token=tok, src=s):
                    consume(cur, s)
                    produce(cur, d)
                    if tok is not None:
                        produce(cur, tok)
                case mir.ArrayToSpan(dst=d, src=s):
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
                    else:
                        check_call_args(
                            cur, args, borrowed_by_fn.get(callee, frozenset())
                        )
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
                    check_call_args(cur, args, borrowed_by_fn.get(callee, frozenset()))
                    if cur:
                        fail(
                            f"leaked owned locals before TailCall({callee}): {sorted(cur)}"
                        )
                    return None, raw_owners, defined
                case mir.WriteArcHole(next_out=d, fields=fields, reuse=tok):
                    for _, src in fields:
                        consume(cur, src)
                    if tok is not None:
                        consume(cur, tok)
                    produce(cur, d)
                case mir.StoreArc(src=s):
                    consume(cur, s)
                case mir.CallInto(dst=d, callee=callee, args=args, live_rc=live_rc):
                    check_call_args(
                        cur, args, borrowed_by_fn.get(callee, frozenset()), shift=1
                    )
                    expected_live = frozenset(cur)
                    if frozenset(live_rc) != expected_live:
                        fail(
                            f"CallInto({callee}) live_rc={live_rc} != live={sorted(expected_live)}"
                        )
                    produce(cur, d)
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
