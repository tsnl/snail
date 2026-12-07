"""Work out the owner of every value: elaborate the typed program (hir.py)
into one that says where each value is handed on, counted once more, and let
go of (mir.py).

One walk of a typed body, `Body`, visits each expression's parts and hands
what they came to to the `Owner`, which answers the expression's elaborated
form. A method is elaborated whether or not `main` reaches it, once for each
way a call passes it its arguments.
"""

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial, reduce
from typing import TypeIs, cast

from . import hir, mir, types
from .scopes import Builtin, Context, Method

__all__ = ["lower"]


#
# Public API
#


def lower(context: Context, typed: hir.Program) -> mir.Program:
    program = Program(context, typed)
    definitions = reversed(tuple(typed.functions))
    program.pending.extend((definition, ()) for definition in definitions)
    program.lower_requested()
    constants = {
        declared: program.lower_constant(value)
        for declared, value in typed.constants.items()
    }
    return mir.Program(program.functions, constants)


#
# Methods
#


# A method's definition, by its identity, and which arguments it is lent.
type Variant = tuple[int, tuple[bool, ...]]


@dataclass
class Program:
    """The methods elaborated so far, and those a call has asked for since."""

    context: Context
    typed: hir.Program
    functions: dict[Variant, mir.Function] = field(
        default_factory=dict[Variant, mir.Function]
    )
    pending: list[Variant] = field(default_factory=list[Variant])
    uses: Uses = field(default_factory=lambda: Uses())

    def request(self, method: Method, lent: tuple[bool, ...]) -> None:
        """Ask for a method as a call passes it its arguments: for each
        definition it may turn out to be, when a bound promised it."""
        definitions = self.context.implementations(method)
        self.pending.extend((id(node), lent) for node in definitions)

    def lower_requested(self) -> None:
        while self.pending:
            variant = self.pending.pop()
            if variant not in self.functions:
                self.functions[variant] = self.lower_function(*variant)

    def lower_function(self, definition: int, lent: tuple[bool, ...]) -> mir.Function:
        typed = self.typed.functions[definition]
        parameters = tuple(
            mir.Parameter(loc=p.loc, name=p.name, type=p.type) for p in typed.parameters
        )
        body = None if typed.body is None else self.lower_body(typed, typed.body, lent)
        return mir.Function(
            loc=typed.loc,
            name=typed.name,
            parameters=parameters,
            result=typed.result,
            body=body,
            lent=lent,
        )

    def lower_body(
        self, typed: hir.Function, body: hir.Expr, lent: tuple[bool, ...]
    ) -> mir.Expr:
        kept = dict(zip((p.name for p in typed.parameters), lent, strict=False))
        variables = {
            p.name: Value(
                mir.Local(loc=p.loc, type=p.type, name=p.name),
                lent=kept.get(p.name, False),
            )
            for p in typed.parameters
        }
        fields = self_fields(typed, variables)
        self.trace_body(body, tuple(variables), frozenset(fields))
        names = Names(dict.fromkeys(variables, 1))
        walk = Body(Owner(self, names), {**fields, **variables})
        return walk.branch(body, walk.dead(body))

    def lower_constant(self, value: hir.Expr) -> mir.Expr:
        return Body(Owner(self, Names()), {}).expr(value).expr

    def trace_body(
        self,
        body: hir.Expr,
        parameters: tuple[str, ...],
        aliases: frozenset[str],
    ) -> None:
        """Find where each variable of a body is used last, once for the body.
        `aliases` are the fields of `self` that a method reads by their names:
        a mention of one is a use of `self`."""
        if id(body) in self.uses.dead:
            return
        variables = {n: Var(n) for n in parameters}
        fields = dict.fromkeys(aliases, variables["self"]) if aliases else {}
        scope = {**fields, **variables}
        before = LastUses(self.uses, scope).before(body, frozenset())
        unused = frozenset(variables.values()) - before
        self.uses.dead[id(body)] = names_of(unused)


def self_fields(
    typed: hir.Function, variables: Mapping[str, Value]
) -> dict[str, Value]:
    """What a struct's own method reads by a field's name: the field of
    `self`."""
    if not typed.fields:
        return {}
    receiver = variables["self"]
    return {
        f.name: Value(
            mir.Field(loc=typed.loc, type=f.type, receiver=receiver.expr, index=index),
            lent=receiver.lent,
        )
        for index, f in enumerate(typed.fields)
    }


#
# Expressions
#


@dataclass(frozen=True)
class Body:
    """The walk of one body. It visits the parts of each expression, then
    hands what they came to to the owner. `values` is what each name reads."""

    owner: Owner
    values: Mapping[str, Value]

    def branch(self, node: hir.Expr, entry: tuple[mir.Expr, ...]) -> mir.Expr:
        """One way a value comes about where the others do not run: a
        branch, an arm, or a whole body. After what it does on entry, it
        hands its value over, and drops what it left owned."""
        mark = self.owner.pending_mark()
        return sequence(entry, self.owner.handed_over(self.expr(node), mark))

    def dead(self, node: hir.Expr) -> tuple[mir.Expr, ...]:
        """What drops, on entry to a branch, the variables that neither it
        nor what follows uses."""
        return self.drops_named(self.uses.dead.get(id(node), ()))

    def expr(self, node: hir.Expr) -> Value:
        mark = self.owner.pending_mark()
        return self.owner.without_temporaries(self.expr_by_kind(node, mark), mark)

    def exprs(self, nodes: tuple[hir.Expr, ...]) -> tuple[Value, ...]:
        return tuple(map(self.expr, nodes))

    def expr_by_kind(self, node: hir.Expr, mark: int) -> Value:
        owner, loc, type_ = self.owner, node.loc, node.type
        match node:
            case hir.Literal(value=value):
                return Value(mir.Literal(loc=loc, type=type_, value=value))
            case hir.Local():
                return self.local(node)
            case hir.ConstParameter(name=name):
                return Value(mir.ConstParameter(loc=loc, type=type_, name=name))
            case hir.Constant(declaration=declared):
                return Value(mir.Constant(loc=loc, type=type_, declaration=declared))
            case hir.Let():
                return self.let_expr(node)
            case hir.Seq(first=first, then=then):
                return owner.visit_seq(node, self.expr(first), self.expr(then))
            case hir.If():
                return self.if_expr(node)
            case hir.Match():
                return self.match_expr(node)
            case hir.Box():
                return self.box_expr(node)
            case hir.Deref(operand=operand):
                return unbox(self.expr(operand))
            case hir.Operation(operands=operands):
                return owner.visit_operation(node, self.exprs(operands))
            case hir.Logical(left=left, right=right):
                sides = self.expr(left), self.expr(right)
                skipped = self.drops_named(self.uses.skipped.get(id(node), ()))
                return owner.visit_logical(node, *sides, skipped)
            case hir.Fmt(arguments=arguments):
                return owner.visit_fmt(node, self.exprs(arguments))
            case hir.Array(elements=elements):
                return owner.visit_array(node, self.exprs(elements))
            case hir.Record(values=values) | hir.Case(values=values):
                return owner.made(owner.built(node, self.exprs(values)))
            case hir.Dot(receiver=receiver):
                return owner.visit_dot(node, unbox_fully(self.expr(receiver)))
            case hir.Index(receiver=receiver, index=index):
                indexed = unbox_fully(self.expr(receiver))
                return owner.visit_index(node, indexed, self.expr(index))
            case hir.Lambda():
                return self.lambda_expr(node)
            case hir.Call(callee=callee, arguments=arguments):
                closure, given = self.expr(callee), self.exprs(arguments)
                return owner.visit_call(node, closure, given, mark)
            case hir.MethodCall():
                return self.method_call(node, mark)
            case _:
                raise NotImplementedError()

    #
    # Names and boxes
    #

    def local(self, node: hir.Local) -> Value:
        last = self.uses.last.get(id(node))
        dying = None if last is None else self.values[last]
        return self.owner.visit_local(node, self.values[node.name], dying)

    def box_expr(self, node: hir.Box) -> Value:
        """`&E.C { .. }` and `&S { .. }` are built where their box keeps
        them: what is boxed is then no value of its own."""
        owner = self.owner
        match node.operand:
            case hir.Record() | hir.Case() as built:
                boxed = owner.built(built, self.exprs(built.values))
            case operand:
                boxed = owner.taken(self.expr(operand))
        return owner.made(mir.Box(loc=node.loc, type=node.type, operand=boxed))

    #
    # Control
    #

    def if_expr(self, node: hir.If) -> Value:
        condition = self.expr(node.condition)
        consequence = self.branch(node.consequence, self.dead(node.consequence))
        alternative = self.branch(node.alternative, self.dead(node.alternative))
        return self.owner.made(
            mir.If(
                loc=node.loc,
                type=node.type,
                condition=condition.expr,
                consequence=consequence,
                alternative=alternative,
            )
        )

    def let_expr(self, node: hir.Let) -> Value:
        """What the init left owned and no name took is dropped once the
        names are bound."""
        owner, pattern = self.owner, node.pattern
        mark = owner.pending_mark()
        init = self.expr(node.init)
        if isinstance(pattern, hir.Bind):
            inner, around = self.let_name(pattern, init, node.body)
        else:
            inner, around = self.let_pattern(pattern, init, node.body)
        left = owner.drops_since(mark)
        body = inner.expr(node.body)
        return replace(body, expr=around(sequence(left, body.expr)))

    def let_name(
        self, pattern: hir.Bind, init: Value, body: hir.Expr
    ) -> tuple[Body, Around]:
        """A `let` of one name, which owns the value unless the body never
        uses it."""
        unused = pattern.name in self.uses.unused.get(id(body), frozenset())
        held = init.expr if unused else self.owner.taken(init)
        inner, name = self.with_name(pattern, init.type)
        return inner, partial(let, name, held)

    def let_pattern(
        self, pattern: hir.Pattern, init: Value, body: hir.Expr
    ) -> tuple[Body, Around]:
        name, subject = self.owner.named(init)
        inner, bound = self.bound(
            pattern, self.pattern(pattern, subject), subject, body
        )
        return inner, lambda code: let(name, init.expr, bound(code))

    def match_expr(self, node: hir.Match) -> Value:
        owner = self.owner
        mark = owner.pending_mark()
        value = self.expr(node.value)
        if any(isinstance(arm.pattern, hir.Bind) for arm in node.arms):
            value = owner.bindable(value)
        name, subject = owner.named(value)
        left = owner.take_pending_since(mark)
        arms = tuple(self.match_arm(arm, left, subject) for arm in node.arms)
        none: mir.Expr = mir.Unreachable(loc=node.loc, type=node.type)
        chain = reduce(lambda rest, arm: if_matches(*arm, rest), reversed(arms), none)
        return owner.made(let(name, value.expr, chain))

    def match_arm(
        self, arm: hir.Arm, left: tuple[mir.Local, ...], subject: Value
    ) -> tuple[Test, mir.Expr]:
        """One arm of a match: its test, and its code. What the matched
        value left owned, itself perhaps, is dropped as the arm is entered,
        once each name the arm uses owns its part."""
        owner, test = self.owner, self.pattern(arm.pattern, subject)
        start = owner.restore_pending(left)
        inner, bound = self.bound(arm.pattern, test, subject, arm.body)
        entry = (*self.dead(arm.body), *owner.drops_since(start))
        return test, bound(inner.branch(arm.body, entry))

    #
    # Patterns
    #

    def pattern(self, pattern: hir.Pattern, subject: Value) -> Test:
        """A pattern that tests something meets what a box holds, not the box."""
        owner = self.owner
        subject = unbox_to(subject, pattern.type)
        match pattern:
            case hir.Bind():
                return Test(None, ((pattern, subject),))
            case hir.LiteralPattern(value=value):
                return owner.visit_literal_pattern(pattern, subject, self.expr(value))
            case hir.FieldsPattern(fields=fields):
                values = owner.read_fields(pattern, subject)
                tests = tuple(
                    self.pattern(f, value)
                    for f, value in zip(fields, values, strict=True)
                )
                return owner.visit_fields_pattern(pattern, subject, tests)
            case _:
                return Test(None, ())

    def bound(
        self, pattern: hir.Pattern, test: Test, subject: Value, body: hir.Expr
    ) -> tuple[Body, Around]:
        """A body with a pattern's names bound, and what binds them around
        its code: all at once by taking the subject apart, where the call
        owns it, and each to its part otherwise."""
        apart = self.taken_apart(pattern, subject, body)
        return apart or self.parts_bound(test, body)

    def parts_bound(self, test: Test, body: hir.Expr) -> tuple[Body, Around]:
        """Each name the body uses owns its part of the subject, so the
        subject can be dropped before the body. A part of a lent subject is
        lent."""
        unused = self.uses.unused.get(id(body), frozenset())
        inner, held = self, list[tuple[str, mir.Expr]]()
        for written, value in test.bindings:
            if written.name not in unused:
                inner, name = inner.with_name(written, value.type, value.lent)
                kept = value.expr if value.lent else self.owner.taken(value)
                held.append((name, kept))
        return inner, partial(lets, tuple(held))

    def taken_apart(
        self, pattern: hir.Pattern, subject: Value, body: hir.Expr
    ) -> tuple[Body, Around] | None:
        """The names of a pattern that takes a value apart, each the owner
        of its field: the value's one owner moves its parts out instead of
        counting them. None unless the call owns the value, and the pattern
        names fields and nothing deeper."""
        owner, owned = self.owner, subject.owned
        if not names_fields(pattern) or not owner.owns_whole(subject):
            return None
        fields = owner.context.case_fields(pattern.type, pattern.tag)
        unused = self.uses.unused.get(id(body), frozenset())
        inner, names = self, list[str | None]([None] * len(fields))
        for index, written in zip(pattern.chosen, pattern.fields, strict=True):
            if isinstance(written, hir.Bind) and written.name not in unused:
                inner, names[index] = inner.with_name(written, fields[index].type)
        owner.claim(subject)
        assert owned is not None
        return inner, partial(take, owned.name, pattern.tag, tuple(names))

    #
    # Closures and calls
    #

    def lambda_expr(self, node: hir.Lambda) -> Value:
        """A closure's code is a call of its own: it owns its parameters,
        and only reads what it captured."""
        owner = self.owner
        names = tuple(n for n in sorted(free_names(node)) if n in self.values)
        captured = owner.captured(node, names, self.values)
        parameters = owner.lambda_parameters(node)
        inside = values_in_code(node, names, captured, parameters)
        code = Body(Owner(owner.program, owner.names), inside)
        body = code.branch(node.body, code.dead(node.body))
        return owner.visit_lambda(node, parameters, captured, body)

    def method_call(self, node: hir.MethodCall, mark: int) -> Value:
        """A box is read through until the receiver is what the method is
        a method of."""
        owner, method = self.owner, node.method
        given = self.exprs(node.arguments)
        if takes_receiver(method):
            given = (unbox_to(given[0], method.receiver), *given[1:])
        if isinstance(method, Builtin):
            return owner.visit_builtin_call(node, method, given)
        return owner.visit_method_call(node, method, given, mark)

    #
    # Names
    #

    @property
    def uses(self) -> Uses:
        return self.owner.program.uses

    def with_value(self, name: str, value: Value) -> Body:
        return replace(self, values={**self.values, name: value})

    def with_name(
        self, written: hir.Bind, type_: types.Type, lent: bool = False
    ) -> tuple[Body, str]:
        """A body in which a pattern's name reads a variable of its own,
        and the variable's name."""
        name = self.owner.names.fresh(written.name)
        variable = mir.Local(loc=written.loc, type=type_, name=name)
        return self.with_value(written.name, Value(variable, lent=lent)), name

    def drops_named(self, names: tuple[str, ...]) -> tuple[mir.Expr, ...]:
        return self.owner.drops_of_variables(self.values[name] for name in names)


def values_in_code(
    node: hir.Lambda,
    names: tuple[str, ...],
    captured: tuple[Value, ...],
    parameters: tuple[mir.Parameter, ...],
) -> dict[str, Value]:
    """What each name reads in a closure's code: what was captured, out of
    the environment, and a parameter."""
    captures = {
        name: Value(mir.Capture(loc=node.loc, type=value.type, index=index))
        for index, (name, value) in enumerate(zip(names, captured, strict=True))
    }
    own = {
        name: Value(mir.Local(loc=p.loc, type=p.type, name=p.name))
        for name, p in zip(node.parameters, parameters, strict=True)
    }
    return {**captures, **own}


@dataclass(frozen=True)
class Test:
    """The condition under which a pattern matches, if it tests anything, and
    the part of the value each of its names is bound to."""

    condition: mir.Expr | None
    bindings: tuple[tuple[hir.Bind, Value], ...]


@dataclass
class Owner:
    """What one call owns, and each expression's elaborated form from its
    elaborated parts.

    A variable owns its value, and so does the call for a value it just made.
    The last use of a value hands it on: to a callee, into a new value, to the
    caller. A use before the last counts one more owner of each block the
    value holds, and reading counts nothing. What is handed to nobody is
    dropped where it is used no more.
    """

    program: Program
    names: Names
    # The names under which the call owns what it has yet to hand on or drop,
    # in the order it came to own them. An expression drops what it leaves
    # here once its value no longer reads from it.
    pending: list[mir.Local] = field(default_factory=list[mir.Local])

    @property
    def context(self) -> Context:
        return self.program.context

    #
    # Names and operators
    #

    def visit_local(self, node: hir.Local, value: Value, dying: Value | None) -> Value:
        """A variable's value where it is mentioned. `dying` is the variable
        used last there: this one, or `self` when a field of it is read by
        its name. The call then owns it as it owns a value it just made. A
        lent variable is nobody's here to own."""
        uses = self.program.uses
        copied = id(node) in uses.copied and not value.lent
        if copied and self.context.holds_block(value.type):
            # A later operand hands the variable away: this is a copy of the
            # call's own. As an argument of a call that is over by then, it
            # needs no copy: it is lent.
            if id(node) in uses.lendable:
                return replace(value, stays=True)
            return self.counted_copy(value)
        if id(node) in uses.also_handed and not value.lent:
            return replace(value, stays=False)
        if dying is None or dying.lent:
            return replace(value, stays=dying is None)
        owned = self.own(dying)
        return replace(value, owned=owned if dying is value else None, stays=False)

    def counted_copy(self, value: Value) -> Value:
        """A value with one more owner, which the call owns."""
        return self.made(mir.Dup(loc=value.expr.loc, type=value.type, value=value.expr))

    def visit_seq(self, node: hir.Seq, left: Value, right: Value) -> Value:
        made = mir.Seq(loc=node.loc, type=node.type, first=left.expr, then=right.expr)
        return replace(right, expr=made)

    def visit_operation(
        self, node: hir.Operation, operands: tuple[Value, ...]
    ) -> Value:
        return Value(
            mir.Operation(
                loc=node.loc,
                type=node.type,
                template=node.template,
                operands=tuple(o.expr for o in operands),
                overflow=node.overflow,
            )
        )

    def visit_logical(
        self,
        node: hir.Logical,
        left: Value,
        right: Value,
        skipped: tuple[mir.Expr, ...],
    ) -> Value:
        """`skipped` drops what only the right side uses, when it does not
        run."""
        answer = mir.Literal(loc=node.loc, type=node.type, value=node.operator == "or")
        short = sequence(skipped, answer)
        sides = (right.expr, short) if node.operator == "and" else (short, right.expr)
        return Value(
            mir.If(
                loc=node.loc,
                type=node.type,
                condition=left.expr,
                consequence=sides[0],
                alternative=sides[1],
            )
        )

    def visit_fmt(self, node: hir.Fmt, arguments: tuple[Value, ...]) -> Value:
        """`fmt("a{}b", x)`: the format with each value's text in place of
        its `{}`. Every value is worked out before any is handed or lent to
        its `display`."""
        lent = tuple(map(self.lends, arguments))
        binds, held = self.in_order(self.passed(arguments, lent))
        texts = tuple(
            self.display(method, value, to)
            for method, value, to in zip(node.displays, held, lent, strict=True)
        )
        joined = self.joined(node, texts)
        return replace(joined, expr=lets(binds, joined.expr))

    def display(self, method: Method, value: mir.Expr, lent: bool) -> Value:
        modes = (True,) if lent else ()
        self.program.request(method, modes)
        return self.made(
            mir.MethodCall(
                loc=value.loc,
                type=types.TEXT,
                method=method,
                arguments=(value,),
                lent=modes,
            )
        )

    def joined(self, node: hir.Fmt, texts: tuple[Value, ...]) -> Value:
        """The texts with the format's pieces around them, as one. With
        nothing to join, the one text there is answers."""
        if not texts:
            return Value(
                mir.Literal(loc=node.loc, type=node.type, value=node.pieces[0])
            )
        if len(texts) == 1 and not any(node.pieces):
            return texts[0]
        return self.made(
            mir.Join(
                loc=node.loc,
                type=node.type,
                pieces=node.pieces,
                texts=tuple(t.expr for t in texts),
            )
        )

    #
    # Aggregates
    #

    def visit_array(self, node: hir.Array, elements: tuple[Value, ...]) -> Value:
        taken = self.all_taken(elements)
        return self.made(mir.Array(loc=node.loc, type=node.type, elements=taken))

    def built(self, node: hir.Record | hir.Case, values: tuple[Value, ...]) -> mir.Expr:
        loc, type_, taken = node.loc, node.type, self.all_taken(values)
        if isinstance(node, hir.Record):
            return mir.Record(loc=loc, type=type_, chosen=node.chosen, values=taken)
        return mir.Case(
            loc=loc, type=type_, tag=node.tag, chosen=node.chosen, values=taken
        )

    def visit_dot(self, node: hir.Dot, receiver: Value) -> Value:
        read = mir.Field(
            loc=node.loc, type=node.type, receiver=receiver.expr, index=node.index
        )
        return Value(read, lent=receiver.lent)

    def visit_index(self, node: hir.Index, receiver: Value, index: Value) -> Value:
        return Value(
            mir.Index(
                loc=node.loc, type=node.type, receiver=receiver.expr, index=index.expr
            )
        )

    #
    # Patterns
    #

    def visit_literal_pattern(
        self, pattern: hir.LiteralPattern, subject: Value, literal: Value
    ) -> Test:
        """A text is compared by its `eq`, which is lent both."""
        test, loc, sides = pattern.test, pattern.loc, (subject.expr, literal.expr)
        if isinstance(test, str):
            equal = mir.Operation(
                loc=loc, type=types.BOOL, template=test, operands=sides
            )
            return Test(equal, ())
        lent = (True, True)
        self.program.request(test, lent)
        return Test(
            mir.MethodCall(
                loc=loc, type=types.BOOL, method=test, arguments=sides, lent=lent
            ),
            (),
        )

    def read_fields(
        self, pattern: hir.FieldsPattern, subject: Value
    ) -> tuple[Value, ...]:
        """The fields a pattern meets, read out of the subject."""
        fields = self.context.case_fields(subject.type, pattern.tag)
        return tuple(
            Value(
                mir.Field(
                    loc=pattern.loc,
                    type=fields[index].type,
                    receiver=subject.expr,
                    index=index,
                    tag=pattern.tag,
                ),
                lent=subject.lent,
            )
            for index in pattern.chosen
        )

    def visit_fields_pattern(
        self, pattern: hir.FieldsPattern, subject: Value, tests: tuple[Test, ...]
    ) -> Test:
        conditions = tuple(test.condition for test in tests)
        if pattern.tag is not None:
            is_case = mir.IsCase(
                loc=pattern.loc, type=types.BOOL, value=subject.expr, tag=pattern.tag
            )
            conditions = (is_case, *conditions)
        bindings = tuple(b for test in tests for b in test.bindings)
        return Test(all_conditions(conditions), bindings)

    def named(self, value: Value) -> tuple[str, Value]:
        """A matched value under a name, to be read part by part. The name
        owns it when the call did."""
        owned = value.owned
        name = mir.Local(
            loc=value.expr.loc, type=value.type, name=self.names.temporary()
        )
        if owned is None or owned not in self.pending:
            return name.name, replace(value, expr=name, owned=None)
        self.pending[self.pending.index(owned)] = name
        return name.name, replace(value, expr=name, owned=name)

    def bindable(self, value: Value) -> Value:
        """A value for a name to be bound to the whole of. One read out of
        something else is first a copy of the call's own: what it was read
        out of may be let go of while the name lives."""
        stands = isinstance(value.expr, mir.Local) or value.owned is not None
        if stands or value.lent or not has_owner(value.type):
            return value
        return self.counted_copy(value)

    def owns_whole(self, subject: Value) -> bool:
        """Whether the call owns a value it can take apart: a box of one
        value, or a struct, a record or an enum."""
        type_ = subject.type
        if not self.owns(subject):
            return False
        if isinstance(type_, types.BoxType):
            return not isinstance(type_.element, types.ArrayType | types.BoxType)
        return isinstance(type_, types.StructType | types.RecordType | types.EnumType)

    #
    # Closures and calls
    #

    def captured(
        self, node: hir.Lambda, names: tuple[str, ...], values: Mapping[str, Value]
    ) -> tuple[Value, ...]:
        """What a closure captures. A variable used last there is the
        closure's to own from then on, unless it is lent. A field of `self`
        read by its name is read out of `self`, which then is used last
        there, and is dropped once its field is captured."""
        moved = self.program.uses.moved.get(id(node), frozenset())
        mine = {n for n in moved if not values[n].lent}
        captures = tuple(
            replace(values[n], owned=self.own(values[n])) if n in mine else values[n]
            for n in names
        )
        for other in sorted(mine - frozenset(names)):
            self.own(values[other])
        return captures

    def lambda_parameters(self, node: hir.Lambda) -> tuple[mir.Parameter, ...]:
        assert isinstance(node.type, types.FnType)
        return tuple(
            mir.Parameter(loc=node.loc, name=self.names.fresh(name), type=type_)
            for name, type_ in zip(node.parameters, node.type.params, strict=True)
        )

    def visit_lambda(
        self,
        node: hir.Lambda,
        parameters: tuple[mir.Parameter, ...],
        captured: tuple[Value, ...],
        body: mir.Expr,
    ) -> Value:
        return self.made(
            mir.Lambda(
                loc=node.loc,
                type=node.type,
                parameters=parameters,
                captures=self.all_taken(captured),
                body=body,
            )
        )

    def visit_call(
        self,
        node: hir.Call,
        callee: Value,
        arguments: tuple[Value, ...],
        mark: int,
    ) -> Value:
        """Call the code a closure holds. The code owns the closure's
        environment as it owns any argument: taking the closure hands it
        over, or counts it."""

        def call(operands: tuple[mir.Expr, ...]) -> mir.Expr:
            closure, *given = operands
            return mir.Call(
                loc=node.loc, type=node.type, callee=closure, arguments=tuple(given)
            )

        operands = (self.taken(callee), *self.all_taken(arguments))
        return self.called(call, operands, self.drops_since(mark))

    def visit_builtin_call(
        self, node: hir.MethodCall, method: Builtin, given: tuple[Value, ...]
    ) -> Value:
        """A method the compiler supplies reads its arguments."""
        if method.name == "set":
            return self.visit_set(node, method, given)
        arguments = tuple(v.expr for v in given)
        call = mir.MethodCall(
            loc=node.loc, type=node.type, method=method, arguments=arguments
        )
        return self.made(call) if method.name in MAKERS else Value(call)

    def visit_set(
        self, node: hir.MethodCall, method: Builtin, given: tuple[Value, ...]
    ) -> Value:
        """`s.set(i, v)` is s itself, changed where its owner has it. The
        call owns the span, as a counted copy unless it was its own already,
        and the span takes the new element."""
        span, index, element = given
        mine = span if self.owns(span) else self.counted_copy(span)
        assert mine.owned is not None
        operands = (mine.expr, index.expr, self.taken(element))
        change = mir.MethodCall(
            loc=node.loc, type=types.UNIT, method=method, arguments=operands
        )
        changed = mir.Seq(loc=node.loc, type=node.type, first=change, then=mine.owned)
        return replace(mine, expr=changed)

    def visit_method_call(
        self,
        node: hir.MethodCall,
        method: Method,
        given: tuple[Value, ...],
        mark: int,
    ) -> Value:
        """Each argument is handed over when this call owns it, and lent
        otherwise; the method is elaborated for the way it is passed them.
        What is lent is a variable that stands where it is, or what was lent
        to this call, so nothing the method reads is dropped before it
        returns. A function of the host only reads: it is lent everything,
        and nothing is dropped before it returns."""
        extern = method.node.link_name is not None
        lent = tuple(extern or self.lends(a) for a in given)
        modes = lent if any(lent) else ()
        self.program.request(method, modes)

        def call(operands: tuple[mir.Expr, ...]) -> mir.Expr:
            return mir.MethodCall(
                loc=node.loc,
                type=node.type,
                method=method,
                type_arguments=node.type_arguments,
                arguments=operands,
                lent=modes,
            )

        operands = self.passed(given, lent)
        drops = () if extern else self.drops_since(mark)
        return self.called(call, operands, drops)

    def called(
        self,
        call: Callable[[tuple[mir.Expr, ...]], mir.Expr],
        operands: tuple[mir.Expr, ...],
        drops: tuple[mir.Expr, ...],
    ) -> Value:
        """A call, which owns its result. `drops` let go of what was owned
        since the call began and handed to nobody: they come before the
        call, so that a call in tail position stays one, and after its
        operands, which are worked out first, in order."""
        if not drops:
            return self.made(call(operands))
        binds, held = self.in_order(operands)
        made = self.made(call(held))
        return replace(made, expr=lets(binds, sequence(drops, made.expr)))

    def in_order(
        self, operands: tuple[mir.Expr, ...]
    ) -> tuple[Binds, tuple[mir.Expr, ...]]:
        """Each operand under a name, so that it is worked out where the
        name is bound: what binds the names, and the operands as they are
        then read. A name and a literal stay as they are: nothing changes
        them."""
        binds, held = list[tuple[str, mir.Expr]](), list[mir.Expr]()
        for operand in operands:
            if not isinstance(operand, mir.Local | mir.Literal):
                name = self.names.temporary()
                binds.append((name, operand))
                operand = mir.Local(loc=operand.loc, type=operand.type, name=name)
            held.append(operand)
        return tuple(binds), tuple(held)

    def passed(
        self, arguments: tuple[Value, ...], lent: tuple[bool, ...]
    ) -> tuple[mir.Expr, ...]:
        """Arguments as the callee gets them: each as it is when it is lent,
        and the callee's to own otherwise."""
        return tuple(
            a.expr if to else self.taken(a)
            for a, to in zip(arguments, lent, strict=True)
        )

    def lends(self, argument: Value) -> bool:
        """Whether an argument is lent to its callee and not handed over. A
        call hands over what it owns: a value it made, or a variable at its
        last use. It lends what is lent to it, and a variable that is used
        again later, read where it stands. Anything else is handed over as a
        copy: a part of a variable at its last use is dropped with the
        variable, before the call."""
        if not has_owner(argument.type):
            return False
        if argument.lent:
            return True
        stands = argument.stays and isinstance(argument.expr, mir.Local)
        return stands and not self.owns(argument)

    #
    # Ownership
    #

    def made(self, expr: mir.Expr) -> Value:
        """A value the call just made, which it owns: whoever takes it next
        owns it without counting, and if nobody does it is dropped."""
        if not has_owner(expr.type):
            return Value(expr)
        name = mir.Local(loc=expr.loc, type=expr.type, name=self.names.temporary())
        self.pending.append(name)
        own = mir.Own(loc=expr.loc, type=expr.type, name=name.name, value=expr)
        return Value(own, name)

    def own(self, variable: Value) -> mir.Local | None:
        """Note that the call owns a variable from its last use on."""
        name = variable.expr
        if not has_owner(name.type) or not isinstance(name, mir.Local):
            return None
        self.pending.append(name)
        return name

    def owns(self, value: Value) -> bool:
        """Whether this call owns a value and has yet to hand it on."""
        return value.owned is not None and value.owned in self.pending

    def claim(self, value: Value) -> bool:
        owned = value.owned
        if owned is None or owned not in self.pending:
            return False
        self.pending.remove(owned)
        return True

    def taken(self, value: Value) -> mir.Expr:
        """A value for a new owner. One this call owns is handed over as it
        is, and a number or a literal is nobody's to count. Of any other,
        each block it holds counts one more owner."""
        free = isinstance(value.expr, mir.Literal | mir.Constant)
        if self.claim(value) or free or not has_owner(value.type):
            return value.expr
        return mir.Dup(loc=value.expr.loc, type=value.type, value=value.expr)

    def all_taken(self, values: tuple[Value, ...]) -> tuple[mir.Expr, ...]:
        return tuple(map(self.taken, values))

    def handed_over(self, value: Value, mark: int) -> mir.Expr:
        """A value for someone else to own, once what was owned since a mark
        and handed to nobody is dropped."""
        taken = self.taken(value)
        return self.then_dropped(taken, self.drops_since(mark))

    def without_temporaries(self, value: Value, mark: int) -> Value:
        """Drop what was owned since a mark and handed to nobody, after a
        value is worked out. A value this call does not own may be read out
        of one of those, unless it is a number: then they are left for
        whoever takes the value, or for an expression around this one."""
        owned = value.owned
        left = tuple(o for o in self.pending[mark:] if o != owned)
        if not left or (owned is None and has_owner(value.type)):
            return value
        self.pending[mark:] = (o for o in self.pending[mark:] if o == owned)
        return replace(value, expr=self.then_dropped(value.expr, self.drops(left)))

    def then_dropped(self, value: mir.Expr, drops: tuple[mir.Expr, ...]) -> mir.Expr:
        """A value, held while what it no longer reads from is dropped."""
        if not drops:
            return value
        held = mir.Local(loc=value.loc, type=value.type, name=self.names.temporary())
        return let(held.name, value, sequence(drops, held))

    def pending_mark(self) -> int:
        return len(self.pending)

    def take_pending_since(self, mark: int) -> tuple[mir.Local, ...]:
        rest = tuple(self.pending[mark:])
        del self.pending[mark:]
        return rest

    def restore_pending(self, owned: tuple[mir.Local, ...]) -> int:
        mark = self.pending_mark()
        self.pending.extend(owned)
        return mark

    def drops_since(self, mark: int) -> tuple[mir.Expr, ...]:
        return self.drops(self.take_pending_since(mark))

    def drops_of_variables(self, variables: Iterable[Value]) -> tuple[mir.Expr, ...]:
        """A lent variable is not this call's to drop."""
        mine = (v.expr for v in variables if not v.lent)
        return self.drops(name for name in mine if isinstance(name, mir.Local))

    def drops(self, owned: Iterable[mir.Local]) -> tuple[mir.Expr, ...]:
        """What lets go of each name's value. One that holds no block has
        nothing to let go of."""
        return tuple(
            mir.Drop(loc=name.loc, type=types.UNIT, name=name.name)
            for name in owned
            if self.context.holds_block(name.type)
        )


@dataclass(frozen=True)
class Value:
    """An elaborated expression, and whose its value is."""

    expr: mir.Expr
    # The name this call owns the value as, while it has yet to hand it on or
    # drop it: a value it just made, or a variable at its last use. Without
    # it the value is read out of something that outlives the reading.
    owned: mir.Local | None = None
    # Lent for this call: read here, owned and dropped by someone who
    # outlives the call. A parameter the caller keeps, and what is read out
    # of one.
    lent: bool = False
    # A variable where it is mentioned and used again afterwards: it is
    # still there when a call it is passed to returns, so the call may be
    # lent it. A part read out of a variable at its last use is not.
    stays: bool = False

    @property
    def type(self) -> types.Type:
        return self.expr.type


@dataclass
class Names:
    """The names bound in one function, its closures included: each is bound
    once."""

    bound: dict[str, int] = field(default_factory=dict[str, int])
    made: int = 0

    def fresh(self, name: str) -> str:
        """A variable's name: its own, when it is the first of that name."""
        self.bound[name] = count = self.bound.get(name, 0) + 1
        return name if count == 1 else f"{name}.{count}"

    def temporary(self) -> str:
        """A name for what the source gives none. No source name has `%`."""
        self.made += 1
        return f"%{self.made}"


#
# Last uses
#


@dataclass(eq=False)
class Var:
    """A variable of a body, while its uses are traced: two of one name are
    two variables."""

    name: str


@dataclass
class Uses:
    """Where the variables of the bodies traced so far are used last, by the
    identity of the syntax: what elaborating asks so that a value is handed
    on at its last use and dropped where it is used no more."""

    # A mention of a variable, to the variable that is used last there: the
    # one named, or `self` when a field of it is.
    last: dict[int, str] = field(default_factory=dict[int, str])
    # An expression, to the variables dropped on entry to it, which neither
    # it nor what follows uses: a branch, or a body and its parameters.
    dead: dict[int, tuple[str, ...]] = field(default_factory=dict[int, tuple[str, ...]])
    # An `and` or an `or`, to the variables dropped when its right side is
    # not evaluated.
    skipped: dict[int, tuple[str, ...]] = field(
        default_factory=dict[int, tuple[str, ...]]
    )
    # A closure, to the variables it captures that are used last there.
    moved: dict[int, frozenset[str]] = field(default_factory=dict[int, frozenset[str]])
    # The body of a `let` or of an arm, to the names bound for it that it
    # never uses.
    unused: dict[int, frozenset[str]] = field(default_factory=dict[int, frozenset[str]])
    # The mentions that take a counted copy, since a later operand of an
    # expression around them hands the variable away.
    copied: set[int] = field(default_factory=set[int])
    # Those of them that are an argument of a call, and are copied only for
    # what follows the call: lent to the call, they need no copy.
    lendable: set[int] = field(default_factory=set[int])
    # The mentions of a variable as an operand after an operand of the same
    # expression that hands it away: a call must not be lent what it is also
    # handed, so such a mention is a copy.
    also_handed: set[int] = field(default_factory=set[int])


@dataclass(frozen=True)
class LastUses:
    """Find where each variable of a body is used last, noting it in `uses`.

    `before` answers the variables that are live before an expression, from
    those live after it. It goes backward through the expression, against the
    order of evaluation: a mention of a variable that is not live after it is
    its last. A variable one branch uses and another does not is dropped on
    entry to the other.

    `held` are the variables that a later operand of some expression around
    this one uses last. What an earlier operand reads out of one of them may
    be held unread while the later operand hands the variable away, so such
    a mention takes a counted copy.
    """

    uses: Uses
    scope: Mapping[str, Var]
    held: frozenset[Var] = frozenset()

    def before(self, node: hir.Expr, live: frozenset[Var]) -> frozenset[Var]:
        match node:
            case hir.Local(name=name) if name in self.scope:
                return self.before_mention(node, live)
            case hir.Let(pattern=pattern, init=init, body=body):
                return self.before(init, self.before_bound(pattern, body, live))
            case hir.If():
                return self.before_if(node, live)
            case hir.Logical():
                return self.before_logical(node, live)
            case hir.Match():
                return self.before_match(node, live)
            case hir.Lambda():
                return self.before_lambda(node, live)
            case _:
                return self.before_operands(node, live)

    def before_mention(self, node: hir.Local, live: frozenset[Var]) -> frozenset[Var]:
        variable = self.scope[node.name]
        if variable not in live:
            self.uses.last[id(node)] = variable.name
        elif variable in self.held:
            self.uses.copied.add(id(node))
        return live | {variable}

    def before_bound(
        self, pattern: hir.Pattern, body: hir.Expr, live: frozenset[Var]
    ) -> frozenset[Var]:
        """What is live before a body, outside the names bound for it."""
        own = {n: Var(n) for n in bound_names(pattern)}
        inside = replace(self, scope={**self.scope, **own}).before(body, live)
        unused = frozenset(n for n, v in own.items() if v not in inside)
        self.uses.unused[id(body)] = unused
        return inside - frozenset(own.values())

    def before_if(self, node: hir.If, live: frozenset[Var]) -> frozenset[Var]:
        first = self.before(node.consequence, live)
        second = self.before(node.alternative, live)
        self.uses.dead[id(node.consequence)] = names_of(second - first)
        self.uses.dead[id(node.alternative)] = names_of(first - second)
        return self.before(node.condition, first | second)

    def before_logical(self, node: hir.Logical, live: frozenset[Var]) -> frozenset[Var]:
        inside = self.before(node.right, live)
        self.uses.skipped[id(node)] = names_of(inside - live)
        return self.before(node.left, inside)

    def before_match(self, node: hir.Match, live: frozenset[Var]) -> frozenset[Var]:
        befores = tuple(
            self.before_bound(arm.pattern, arm.body, live) for arm in node.arms
        )
        every = live.union(*befores)
        for arm, before in zip(node.arms, befores, strict=True):
            self.uses.dead[id(arm.body)] = names_of(every - before)
        return self.before(node.value, every)

    def before_lambda(self, node: hir.Lambda, live: frozenset[Var]) -> frozenset[Var]:
        scope = self.scope
        captured = frozenset(scope[n] for n in free_names(node) if n in scope)
        self.uses.moved[id(node)] = frozenset(v.name for v in captured - live)
        own = {name: Var(name) for name in node.parameters}
        inside = LastUses(self.uses, own).before(node.body, frozenset())
        self.uses.dead[id(node.body)] = names_of(frozenset(own.values()) - inside)
        return live | captured

    def before_operands(self, node: hir.Expr, live: frozenset[Var]) -> frozenset[Var]:
        """Operands, last first. Whatever a later one uses and nothing after
        the whole does, it uses last; unless an earlier operand is the
        variable itself. That one hands it on, and the later ones only read
        it or count it: every operand is evaluated before the expression
        takes any, so the reading comes first."""
        operands = subexpressions(node)
        after, handed_on = live, self.handed_on(operands, live)
        for index, operand in reversed(tuple(enumerate(operands))):
            handed = frozenset(v for v, at in handed_on.items() if at < index)
            mine = next((v for v, at in handed_on.items() if at == index), None)
            if mine is not None and mine in live:
                self.uses.last[id(operand)] = mine.name
                continue
            later = (live - after) - handed
            inner = replace(self, held=self.held | later)
            live = inner.before(operand, live | handed)
            if isinstance(node, hir.MethodCall) and self.lends(operand, later | handed):
                self.uses.lendable.add(id(operand))
            if self.is_variable(operand) and self.scope[operand.name] in handed:
                self.uses.also_handed.add(id(operand))
        return live

    def lends(self, operand: hir.Expr, later: frozenset[Var]) -> bool:
        """Whether an argument is a variable that is copied here only because
        something after the call it is passed to hands it away."""
        if not self.is_variable(operand):
            return False
        return id(operand) in self.uses.copied and self.scope[operand.name] not in later

    def is_variable(self, operand: hir.Expr) -> TypeIs[hir.Local]:
        return isinstance(operand, hir.Local) and operand.name in self.scope

    def handed_on(
        self, operands: tuple[hir.Expr, ...], after: frozenset[Var]
    ) -> dict[Var, int]:
        """Each variable that is itself an operand and is not used after the
        whole, to the first operand that is it. A field of `self` read by
        its name is a part of `self`, not `self`: handing it on leaves the
        rest for the operands after it to read."""
        first: dict[Var, int] = {}
        for index, operand in enumerate(operands):
            if self.is_variable(operand):
                variable = self.scope[operand.name]
                if variable.name == operand.name:
                    first.setdefault(variable, index)
        return {v: at for v, at in first.items() if v not in after}


def free_names(node: hir.Expr) -> frozenset[str]:
    match node:
        case hir.Local(name=name):
            return frozenset((name,))
        case hir.Let(pattern=pattern, init=init, body=body):
            return free_names(init) | (free_names(body) - bound_names(pattern))
        case hir.Lambda(parameters=parameters, body=body):
            return free_names(body) - frozenset(parameters)
        case hir.Match(value=value, arms=arms):
            return free_names(value).union(
                *(free_names(a.body) - bound_names(a.pattern) for a in arms)
            )
        case _:
            return frozenset[str]().union(*map(free_names, subexpressions(node)))


def names_of(variables: frozenset[Var]) -> tuple[str, ...]:
    return tuple(sorted(v.name for v in variables))


def bound_names(pattern: hir.Pattern) -> frozenset[str]:
    match pattern:
        case hir.Bind(name=name):
            return frozenset((name,))
        case hir.FieldsPattern(fields=fields):
            return frozenset[str]().union(*map(bound_names, fields))
        case _:
            return frozenset()


def subexpressions(node: hir.Expr) -> tuple[hir.Expr, ...]:
    """The expressions directly inside one, in the order they are evaluated.
    A match's arms are not among them."""
    found: list[hir.Expr] = []
    for f in dataclasses.fields(node):
        value = cast(object, getattr(node, f.name))
        items = cast(
            tuple[object, ...], value if isinstance(value, tuple) else (value,)
        )
        found.extend(i for i in items if isinstance(i, hir.Expr))
    return tuple(found)


#
# Pieces of elaborated code
#


# What binds a pattern's names around the code that reads them.
type Around = Callable[[mir.Expr], mir.Expr]

type Binds = tuple[tuple[str, mir.Expr], ...]

# The methods the compiler supplies that answer a new value, which the call
# owns. What the others answer is a number, or is read out of the receiver.
MAKERS = frozenset({"concat", "span", "make", "subspan"})


def has_owner(type_: types.Type) -> bool:
    """Whether a value of the type is owned: it may hold a block, or be
    bytes in memory that are its owner's alone. A number, a Bool and `()`
    are copied wherever they go."""
    return not isinstance(type_, types.PrimitiveType) or type_ == types.TEXT


def takes_receiver(method: Method | Builtin) -> bool:
    if isinstance(method, Builtin):
        return not method.static
    return method.node.has_self


def names_fields(pattern: hir.Pattern) -> TypeIs[hir.FieldsPattern]:
    """Whether a pattern names the fields of a value and nothing deeper."""
    if not isinstance(pattern, hir.FieldsPattern):
        return False
    return all(isinstance(f, hir.Bind | hir.Wildcard) for f in pattern.fields)


def unbox(boxed: Value) -> Value:
    assert isinstance(boxed.type, types.BoxType)
    held = mir.Deref(loc=boxed.expr.loc, type=boxed.type.element, operand=boxed.expr)
    return Value(held, lent=boxed.lent)


def unbox_fully(value: Value) -> Value:
    while isinstance(value.type, types.BoxType):
        value = unbox(value)
    return value


def unbox_to(value: Value, to: types.Type) -> Value:
    while value.type != to:
        value = unbox(value)
    return value


def let(name: str, value: mir.Expr, body: mir.Expr) -> mir.Expr:
    return mir.Let(loc=body.loc, type=body.type, name=name, value=value, body=body)


def lets(binds: Binds, body: mir.Expr) -> mir.Expr:
    return reduce(lambda inner, bind: let(*bind, inner), reversed(binds), body)


def sequence(effects: tuple[mir.Expr, ...], value: mir.Expr) -> mir.Expr:
    """Each effect in turn, then the value."""
    return reduce(
        lambda then, first: mir.Seq(
            loc=first.loc, type=then.type, first=first, then=then
        ),
        reversed(effects),
        value,
    )


def take(
    subject: str, tag: int | None, names: tuple[str | None, ...], body: mir.Expr
) -> mir.Expr:
    return mir.Take(
        loc=body.loc, type=body.type, subject=subject, tag=tag, names=names, body=body
    )


def if_matches(test: Test, matched: mir.Expr, otherwise: mir.Expr) -> mir.Expr:
    """An arm's code where its pattern matches, and the arms after it
    otherwise."""
    if test.condition is None:
        return matched
    return mir.If(
        loc=matched.loc,
        type=matched.type,
        condition=test.condition,
        consequence=matched,
        alternative=otherwise,
    )


def all_conditions(conditions: tuple[mir.Expr | None, ...]) -> mir.Expr | None:
    present = tuple(c for c in conditions if c is not None)
    if not present:
        return None
    return reduce(
        lambda met, c: mir.If(
            loc=c.loc,
            type=types.BOOL,
            condition=met,
            consequence=c,
            alternative=mir.Literal(loc=c.loc, type=types.BOOL, value=False),
        ),
        present[1:],
        present[0],
    )
