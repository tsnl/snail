"""Find concrete methods that need continuations, and assign their resume PCs."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from . import mir, vocab

__all__ = ["Plan", "Site", "plan"]


@dataclass(frozen=True)
class Site:
    before: int
    parked: int
    returned: int
    returns_never: bool


@dataclass(frozen=True)
class Plan:
    function: mir.Function
    sites: dict[int, Site]
    owners: dict[int, frozenset[int]]


def plan(program: mir.Program) -> dict[str, Plan]:
    callbacks = {
        e.name for e in program.externs if e.link_name.startswith(vocab.CALLBACK_PREFIX)
    }
    if not callbacks:
        return {}
    callers: dict[str, set[str]] = defaultdict(set)
    for fn in program.functions:
        for call in calls(fn.body):
            callers[call.callee].add(fn.name)
    resumable = set(callbacks)
    pending = list(callbacks)
    while pending:
        for caller in callers[pending.pop()] - resumable:
            resumable.add(caller)
            pending.append(caller)

    borrows = frozenset(e.name for e in program.externs)
    never = frozenset(
        f.name for f in (*program.functions, *program.externs) if f.returns_never
    )
    suspended = frozenset(resumable)
    plans: dict[str, Plan] = {}
    for fn in program.functions:
        if fn.name not in resumable:
            continue
        live = mir.verify_function(fn, borrows, never, suspended)
        initial = frozenset(i for i in fn.param_locals if fn.locals[i].layout.has_arc)
        owners = {0: initial}
        sites: dict[int, Site] = {}
        for call in calls(fn.body):
            # Equal Call records at different source occurrences can own different temporaries.
            if (at := live.get(id(call))) is None:
                continue
            pc = len(owners)
            sites[id(call)] = Site(pc, pc + 1, pc + 2, call.callee in never)
            owners.update(((pc, at.before), (pc + 1, at.parked), (pc + 2, at.returned)))
        plans[fn.name] = Plan(fn, sites, owners)
    return plans


def calls(stmts: tuple[mir.Stmt, ...]) -> Iterator[mir.Call]:
    for stmt in stmts:
        match stmt:
            case mir.Call():
                yield stmt
            case mir.If(then=yes, otherwise=no):
                yield from calls(yes)
                yield from calls(no)
            case mir.Loop(body=body):
                yield from calls(body)
            case _:
                pass
