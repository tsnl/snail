# Dependent types

What Snail's types are once they are values, and where the compiler decides each
question about them. The design was agreed before it was built; this note says what is
built, and what is not yet.

## Values

A type is a value: `Arr(f32, n)` is a call, `Type` is the type of types, and `Type` is a
`Type`. A def can take a type and answer one:

```snail
def Pair(T: Type) := struct { first: T, second: T };

def List(T: Type) := Option(&Cons(T));

def zeros(D: Type, n: usize): Span(D) = Span(D).make(n, |_| D.zero());
```

`struct`, `enum` and `trait` are expressions. Each makes a new type, which is the same
type each time the expression is evaluated with the same values for the outer names it
mentions, as in Zig: `Pair(i32)` is one type wherever it is written. A parameter that no
field mentions makes no new type; `Phantom(x)` is an empty struct keyed by its argument,
which a field holds to make it count.

## Stages

A value whose type has no layout is static: a type, a trait, a function. Every other
value is known when the program runs, unless a signature needs it to lay out a value: `n`
in `def grow(n: usize, xs: Arr(f32, n)): Arr(f32, n + 1)` is static, because `xs` has no
size without it. A static parameter is given at a call like any other, `zeros(f32, 3)`,
or, when it is written in `for[..]`, found by matching the parameter types against the
arguments' types; an impl's are found by matching its type against the receiver's.

## Checking

Each def is checked once, where it is written, with each static parameter standing for no
value in particular: a neutral. A type in a signature or a body is evaluated, so a call in
it runs, and a struct expression makes its type. Two types are the same when their normal
forms are: an integer in a type is a polynomial in the neutrals it mentions, modulo 2 to
the width of its type, and anything else that cannot be evaluated further is compared by
its structure. That is the only judgment about types; there is no `where`, so a condition
such as two counts being equal is checked when the program runs, by the code that needs
it.

## Evaluation

One evaluator serves the checker, consts and the copies: a machine over the typed tree
with explicit frames, so no recursion of the program is a recursion of the compiler. It
computes as the program would when it runs, with Wasm's arithmetic, and gives up after a
budget of steps. A neutral evaluates to itself.

## Copies

Between `hir_lower` and `mir_lower`, `copies.py` starts from `main` and makes a copy of
each def a call reaches, once for each set of values its static parameters take: in the
copy, every type is evaluated and every neutral replaced, so ownership (`mir_lower`) and
layout (`lir_lower`) only ever see closed types.
