"""Random programs over texts, spans, lists and a struct, each with what it must print.

Every expression is made together with its value, worked out here as the
language defines it, so a program is checked against no other compiler. Values
are shared, handed on, set in place, taken apart and rebuilt in every mix a
few levels of nesting allow, which is where a count is lost or taken twice.

    uv run python tests/fuzz.py SEED ROUNDS [COUNT]

runs ROUNDS programs of COUNT expressions from SEED on, and names each
expression that prints something else, traps, or leaves a block allocated.
"""

import random
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace

__all__ = ["cases", "program"]


#
# Public API
#


def program(seed: int, count: int) -> tuple[str, str, str]:
    """Declarations, `main`'s body and what it must print: `count` random
    expressions, each shown by a function of its own."""
    return program_of(cases(seed, count))


def cases(seed: int, count: int) -> list[Made[str]]:
    """Each expression that shows a text, and the text."""
    rng = random.Random(seed)
    return [case(rng) for _ in range(count)]


def program_of(made: list[Made[str]]) -> tuple[str, str, str]:
    defs = "\n".join(
        f"def c{i}(): unit = {source};" for i, (source, _) in enumerate(made)
    )
    body = "{ " + " ".join(f"c{i}();" for i in range(len(made))) + " }"
    expected = "".join(f"{text}\n" for _, text in made)
    return f"{DECLARATIONS}\n{defs}\n", body, expected


# An expression's source, and its value.
type Made[V] = tuple[str, V]
type Span = tuple[str, ...]
type Struct = tuple[Span, str]


DECLARATIONS = """\
def List := enum { Nil, Cons { head: string, tail: &List } };

def W := struct { n: i32, v: Span(string), t: string };

def mk(n: usize, tag: i32): Span(string) = Span(string).make(n, |i| fmt("{}s{}", tag, i));
def all(xs: Span(string), i: usize, acc: string): string =
    if (i == xs.len()) { acc } else { all(xs, i + 1, acc.concat(xs[i])) };
def cat(a: string, b: string): string = a.concat(b);
def idt(a: string): string = a;
def ids(a: Span(string)): Span(string) = a;
def pick(c: bool, a: Span(string), b: Span(string)): Span(string) = if (c) { a } else { b };
def pickt(c: bool, a: string, b: string): string = if (c) { b } else { a };
def first(a: Span(string)): string = a[0];
def eqt(a: string, b: string): bool = a.utf8().len() == b.utf8().len();
def w(v: Span(string), t: string): W = W { n = 1, v = v, t = t };
def wv(w: W): Span(string) = w.v;
def wt(w: W): string = w.t;
def sets(a: Span(string), x: string): Span(string) = a.set(0, x);
def cons(h: string, t: &List): &List = &List.Cons { head = h, tail = t };
def lcat(xs: &List, acc: string): string =
    match (xs) {
        List.Nil => acc,
        List.Cons { head, tail } => lcat(tail, acc.concat(head)),
    };
def lmap(xs: &List, x: string): &List =
    match (xs) {
        List.Nil => &List.Nil,
        List.Cons { head, tail } => &List.Cons { head = head.concat(x), tail = lmap(tail, x) },
    };
def ltail(xs: &List): &List =
    match (xs) {
        List.Nil => &List.Nil,
        List.Cons { head = _, tail } => tail,
    };
"""

# The variables every expression starts with.
BOUND = (
    'let t1 = fmt("a{}", 1); let t2 = fmt("b{}", 2); '
    "let s1 = mk(3, 1); let s2 = mk(2, 2); "
    'let l1 = cons(fmt("c{}", 3), cons(fmt("d{}", 4), &List.Nil)); '
    'let w1 = w(mk(2, 3), fmt("w{}", 5)); '
)


def case(rng: random.Random) -> Made[str]:
    scope = Scope(
        rng,
        texts={"t1": "a1", "t2": "b2"},
        spans={"s1": numbered(3, 1), "s2": numbered(2, 2)},
        lists={"l1": ("c3", "d4")},
        structs={"w1": (numbered(2, 3), "w5")},
    )
    depth = rng.choice((2, 3, 3, 4))
    match rng.choice("TSL"):
        case "T":
            source, text = scope.text(depth)
        case "S":
            source, text = shown('all({}, 0, "")', scope.span(depth))
        case _:
            source, text = shown('lcat({}, "")', scope.cells(depth))
    return f"{{ {BOUND}show({source}) }}", text


def numbered(count: int, tag: int) -> Span:
    """What `mk(count, tag)` is."""
    return tuple(f"{tag}s{i}" for i in range(count))


#
# Expressions and their values
#


@dataclass(frozen=True)
class Scope:
    """The variables an expression may mention, by their types, with their
    values. Each method answers a random expression of one type."""

    rng: random.Random
    texts: dict[str, str]
    spans: dict[str, Span]
    lists: dict[str, Span]
    structs: dict[str, Struct]
    named: list[int] = field(default_factory=lambda: [0])

    def text(self, depth: int) -> Made[str]:
        found = self.variable(self.texts, depth)
        if found is not None:
            return found
        if depth <= 0:
            return '"k"', "k"
        d = depth - 1
        forms: tuple[Callable[[], Made[str]], ...] = (
            lambda: joined("cat({}, {})", self.text(d), self.text(d)),
            lambda: wrapped("idt({})", self.text(d)),
            lambda: joined("({}).concat({})", self.text(d), self.text(d)),
            lambda: joined('fmt("{{}}{{}}", {}, {})', self.text(d), self.text(d)),
            lambda: element("first({})", self.span(d), 0),
            lambda: self.indexed(d),
            lambda: shown('all({}, 0, "")', self.span(d)),
            lambda: chosen(self.truth(d), self.text(d), self.text(d)),
            lambda: self.let("T", lambda inner: inner.text(d), d),
            lambda: self.let("S", lambda inner: inner.text(d), d),
            lambda: self.let("L", lambda inner: inner.text(d), d),
            lambda: text_of("wt({})", self.struct(d)),
            lambda: text_of("({}).t", self.struct(d)),
            lambda: self.list_joined(d),
            lambda: self.picked_text(d),
            lambda: self.match(lambda inner: inner.text(d), d),
            lambda: self.closure(d),
        )
        return self.rng.choice(forms)()

    def span(self, depth: int) -> Made[Span]:
        found = self.variable(self.spans, depth)
        if found is not None:
            return found
        if depth <= 0:
            return "mk(2, 9)", numbered(2, 9)
        d = depth - 1
        forms: tuple[Callable[[], Made[Span]], ...] = (
            lambda: wrapped("ids({})", self.span(d)),
            lambda: self.picked_span(d),
            lambda: chosen(self.truth(d), self.span(d), self.span(d)),
            lambda: self.let("S", lambda inner: inner.span(d), d),
            lambda: self.let("T", lambda inner: inner.span(d), d),
            lambda: first_two(self.span(d)),
            lambda: span_of("wv({})", self.struct(d)),
            lambda: span_of("({}).v", self.struct(d)),
            lambda: repeated(self.text(d)),
            lambda: self.set_one(d),
            lambda: replaced("sets({}, {})", self.span(d), 0, self.text(d)),
            lambda: self.set_one(d),
        )
        return self.rng.choice(forms)()

    def cells(self, depth: int) -> Made[Span]:
        found = self.variable(self.lists, depth)
        if found is not None:
            return found
        if depth <= 0:
            return "&List.Nil", ()
        d = depth - 1
        cell = "&List.Cons {{ head = {}, tail = {} }}"
        forms: tuple[Callable[[], Made[Span]], ...] = (
            lambda: consed("cons({}, {})", self.text(d), self.cells(d)),
            lambda: consed(cell, self.text(d), self.cells(d)),
            lambda: each_joined(self.cells(d), self.text(d)),
            lambda: rest("ltail({})", self.cells(d)),
            lambda: chosen(self.truth(d), self.cells(d), self.cells(d)),
            lambda: self.match(lambda inner: inner.cells(d), d),
            lambda: self.let("L", lambda inner: inner.cells(d), d),
        )
        return self.rng.choice(forms)()

    def struct(self, depth: int) -> Made[Struct]:
        found = self.variable(self.structs, depth)
        if found is not None:
            return found
        if depth <= 0:
            return 'w(mk(2, 8), "q")', (numbered(2, 8), "q")
        d = depth - 1
        forms: tuple[Callable[[], Made[Struct]], ...] = (
            lambda: paired("w({}, {})", self.span(d), self.text(d)),
            lambda: paired("W {{ n = 1, v = {}, t = {} }}", self.span(d), self.text(d)),
            lambda: self.let("T", lambda inner: inner.struct(d), d),
        )
        return self.rng.choice(forms)()

    def truth(self, depth: int) -> Made[bool]:
        if depth <= 0:
            return "true", True
        d = depth - 1
        forms: tuple[Callable[[], Made[bool]], ...] = (
            lambda: same_length(self.text(d), self.text(d)),
            lambda: both(self.truth(d), self.truth(d)),
            lambda: either(self.truth(d), self.truth(d)),
            lambda: longer_than_two(self.span(d)),
            lambda: self.rng.choice((("true", True), ("false", False))),
        )
        return self.rng.choice(forms)()

    def variable[V](self, among: dict[str, V], depth: int) -> Made[V] | None:
        if among and (depth <= 0 or self.rng.random() < 0.3):
            name = self.rng.choice(sorted(among))
            return name, among[name]
        return None

    def fresh(self, prefix: str) -> str:
        self.named[0] += 1
        return f"{prefix}{self.named[0]}"

    def indexed(self, depth: int) -> Made[str]:
        index = self.rng.choice((0, 1))
        return element("({})[" + str(index) + "]", self.span(depth), index)

    def set_one(self, depth: int) -> Made[Span]:
        index = self.rng.choice((0, 1))
        form = "({}).set(" + str(index) + ", {})"
        return replaced(form, self.span(depth), index, self.text(depth))

    def list_joined(self, depth: int) -> Made[str]:
        (cells, values), (start, text) = self.cells(depth), self.text(depth)
        return f"lcat({cells}, {start})", text + "".join(values)

    def picked_text(self, depth: int) -> Made[str]:
        truth, a, b = self.truth(depth), self.text(depth), self.text(depth)
        return f"pickt({truth[0]}, {a[0]}, {b[0]})", b[1] if truth[1] else a[1]

    def picked_span(self, depth: int) -> Made[Span]:
        truth, a, b = self.truth(depth), self.span(depth), self.span(depth)
        return f"pick({truth[0]}, {a[0]}, {b[0]})", a[1] if truth[1] else b[1]

    def let[R](
        self, bound: str, result: Callable[[Scope], Made[R]], depth: int
    ) -> Made[R]:
        """`{ let x = e; body }`, where `e` is a text, a span or a list."""
        name = self.fresh("x")
        match bound:
            case "T":
                source, text = self.text(depth)
                inner = replace(self, texts={**self.texts, name: text})
            case "S":
                source, span = self.span(depth)
                inner = replace(self, spans={**self.spans, name: span})
            case _:
                source, cells = self.cells(depth)
                inner = replace(self, lists={**self.lists, name: cells})
        body, answer = result(inner)
        return f"{{ let {name} = {source}; {body} }}", answer

    def match[R](self, result: Callable[[Scope], Made[R]], depth: int) -> Made[R]:
        """A match on a list, whose arm for a cell names its head and tail."""
        head, tail = self.fresh("h"), self.fresh("r")
        subject, cells = self.cells(depth)
        nil, empty = result(self)
        texts = {**self.texts, head: cells[0] if cells else ""}
        inner = replace(self, texts=texts, lists={**self.lists, tail: cells[1:]})
        cons, full = result(inner)
        arm = f"List.Cons {{ head = {head}, tail = {tail} }} => {cons}"
        source = f"match ({subject}) {{ List.Nil => {nil}, {arm} }}"
        return source, full if cells else empty

    def closure(self, depth: int) -> Made[str]:
        """A closure called where it is made."""
        name = self.fresh("p")
        argument, given = self.text(depth)
        inner = replace(self, texts={**self.texts, name: given})
        body, answer = inner.text(depth)
        return f"(|{name}: string| {body})({argument})", answer


def joined(form: str, a: Made[str], b: Made[str]) -> Made[str]:
    return form.format(a[0], b[0]), a[1] + b[1]


def wrapped[V](form: str, a: Made[V]) -> Made[V]:
    return form.format(a[0]), a[1]


def shown(form: str, cells: Made[Span]) -> Made[str]:
    return form.format(cells[0]), "".join(cells[1])


def element(form: str, span: Made[Span], index: int) -> Made[str]:
    return form.format(span[0]), span[1][index]


def span_of(form: str, struct: Made[Struct]) -> Made[Span]:
    return form.format(struct[0]), struct[1][0]


def text_of(form: str, struct: Made[Struct]) -> Made[str]:
    return form.format(struct[0]), struct[1][1]


def chosen[V](truth: Made[bool], then: Made[V], other: Made[V]) -> Made[V]:
    source = f"if ({truth[0]}) {{ {then[0]} }} else {{ {other[0]} }}"
    return source, then[1] if truth[1] else other[1]


def first_two(span: Made[Span]) -> Made[Span]:
    return f"({span[0]}).subspan(0, 2)", span[1][:2]


def repeated(text: Made[str]) -> Made[Span]:
    return f"Span(string).make(2, |i| {text[0]})", (text[1], text[1])


def replaced(form: str, span: Made[Span], index: int, text: Made[str]) -> Made[Span]:
    values = span[1]
    changed = (*values[:index], text[1], *values[index + 1 :])
    return form.format(span[0], text[0]), changed


def consed(form: str, head: Made[str], tail: Made[Span]) -> Made[Span]:
    return form.format(head[0], tail[0]), (head[1], *tail[1])


def each_joined(cells: Made[Span], text: Made[str]) -> Made[Span]:
    source = f"lmap({cells[0]}, {text[0]})"
    return source, tuple(head + text[1] for head in cells[1])


def rest(form: str, cells: Made[Span]) -> Made[Span]:
    return form.format(cells[0]), cells[1][1:]


def paired(form: str, span: Made[Span], text: Made[str]) -> Made[Struct]:
    return form.format(span[0], text[0]), (span[1], text[1])


def same_length(a: Made[str], b: Made[str]) -> Made[bool]:
    return f"eqt({a[0]}, {b[0]})", len(a[1]) == len(b[1])


def both(a: Made[bool], b: Made[bool]) -> Made[bool]:
    return f"({a[0]} and {b[0]})", a[1] and b[1]


def either(a: Made[bool], b: Made[bool]) -> Made[bool]:
    return f"({a[0]} or {b[0]})", a[1] or b[1]


def longer_than_two(span: Made[Span]) -> Made[bool]:
    return f"(({span[0]}).len() > 2)", len(span[1]) > 2


#
# Running many
#


def main() -> None:
    seed, rounds = int(sys.argv[1]), int(sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    wrong = 0
    for at in range(seed, seed + rounds):
        made = cases(at, count)
        if failure(made) is None:
            continue
        for index, one in enumerate(made):
            found = failure([one])
            if found is not None:
                wrong += 1
                print(
                    f"seed {at} case {index}: {found}\n  {one[0]}\n  must print {one[1]}"
                )
    print(f"{rounds} programs of {count} expressions, {wrong} wrong")
    sys.exit(1 if wrong else 0)


def failure(made: list[Made[str]]) -> str | None:
    """What went wrong when the cases ran as one program, or nothing."""
    import test_backend

    declarations, body, expected = program_of(made)
    try:
        printed = test_backend.run(test_backend.main_program(body, declarations))
    except subprocess.CalledProcessError as error:
        return f"failed: {error}"
    return None if printed == expected else f"printed {printed!r}"


if __name__ == "__main__":
    main()
