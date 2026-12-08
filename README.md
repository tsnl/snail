# `snail`

A tiny, portable, and versatile object-oriented, pure functional programming language.

Development targets Python 3.14 only. Run `make` to generate the parser, install
dependencies into the virtual environment, and check the code. The default
target depends on `sync` and `check`; `check` also depends on `sync` and runs Ruff
linting, verifies formatting, and runs strict Basedpyright type checking. Both
explicit and inferred `Any` are reported as errors.

Run `make format` to format Python files, or `uv run ruff check --fix .` to apply
safe lint fixes. Modernization fixes that Ruff considers unsafe require manual
review before applying `--unsafe-fixes`. Run `uv run basedpyright` for type
checking alone. Ruff enforces modern syntax where it has a rule; it does not
require every construct to be a feature introduced in Python 3.14.

## Compile and run

Put Binaryen's `wasm-opt` on `PATH`. Node must support tail calls, and 64-bit
memories for `--arch wasm64`. The compiler takes a source file. The program
starts at that file's own `main`, `def main(): unit = ...;`, which takes nothing:

```sh
uv run snail build examples/hello_world.snail
uv run snail run examples/hello_world.snail
uv run snail run examples/hello_world.snail --target browser
uv run snail run examples/hello_world.snail --arch wasm64
```

`build` writes a bundle to a directory of the program's own,
`build/snail/<stem>-<digest>/`, named by the source file's stem and a digest of
its path, and prints its NodeJS entry point. The bundle is `<stem>.wasm`, the
runtime, and an entry point for each target: `main.mjs` for NodeJS and
`<stem>.html` for a browser. `run` builds the bundle and runs it under NodeJS,
or with `--target browser` serves the page over localhost and opens the browser
(Ctrl-C to stop). `--arch` says how wide an address is: `wasm32` (the default)
or `wasm64`. A build empties its output directory, and writes each stage's
output there as the stage is made, so a failure leaves only those before it:
`<stem>.ast` for every module of the program, `<stem>.hir`, `<stem>.mir`,
`<stem>.lir` and `<stem>.wat`.

## Format

`uv run snail fmt examples/*.snail` writes each source back in the one layout
its syntax has, so how the file was spaced does not survive. A list written
with a trailing comma goes one item per line, a comma after each: a struct's
fields, an enum's cases, a match's arms, a call's arguments. Any other list
stays on one line, however long. A blank line comes between each two
definitions, and between each two members of an impl or a trait.

A block with statements goes over lines of its own, a statement to each and
its value last. A block with only a value stays `{ value }` on its line,
unless the value is over lines or below a comment. A def's body follows its
`=`, and an `else` follows the `}` before it:
`if (a) { x } else if (b) { y } else { z }`. A `for[..]` goes on a line of its
own, above its def or impl.

A comment is a block of `#` lines, written above the line it belongs to: the
definition, member, import group, field, case, arm or line of a block right
below it, or the module when it opens the file and a blank line follows it. A
comment anywhere else, a trailing one too, moves up above the innermost of
those lines that holds its own line, or the next line with code when it has
its lines to itself; with no line of code after it, it is the module's, and
goes at the top of the file. So a comment above an `else` goes above the line
its `if` starts, and one below a def's `=` goes above the def. A comment that
opens a branch's block stays with the branch.

## The language

Each file is a module, named by its path from the entry file's directory:
`geo/points.snail` is `geo.points`. A file starts with what it exports, then
what it imports, then its definitions: each a `def`, an `extern def` or an
`impl`. A file that exports or imports nothing leaves that clause out.

```snail
export { Point, Area, distance }
import {
    geo.shapes { Circle }
}
```

Exporting a struct, enum or trait exports its bundle: the declaration and the
impls under it. A function or a const is exported and imported by its name
alone. Every impl of a trait is under the trait, wherever it is
written, so a trait's methods are in scope wherever the trait is; a type's own
impl is under the type. A call finds methods only among the impls in scope where
it is written. An impl must be in the module that declares its type or its
trait, so every module sees the same impls of a trait. The prelude,
`common.prelude`, is imported whole by every module; it is part of the common
library, below.

A `def` ends with `;`. One whose body is a struct, an enum or a trait declares
it, `def Vec2 := struct { x: f32, y: f32 };`; one with no parameter list is a
const, `def tau: f64 = ...;`; any other is a function,
`def fibonacci(n: i64): i64 = ...;`, even one whose list is empty,
`def main(): unit = ...;`. Every name is one kind of identifier, whatever its
case: what a name stands for, a type, a trait, a function, a const or a local,
is the checker's to say, by scope, and a local's name hides every other. A function is called by its name, `fibonacci(n)`. It is
not a value: a closure that calls it is passed in its place.

A struct is its fields, written in braces like a record type; methods live in
`impl` blocks. `impl Point { ... }` gives a type methods of its own, and
`impl Point: Shape { ... }` implements a trait. A method without `self` is
called on its type, `Point.origin()`. What has nothing in it is written with
empty braces: `def Marker := struct {};`, `def Type := trait {};`,
`impl i8: Eq {}`. A value of a struct with no fields is `Marker {}`. A trait's
methods without a body are required of each impl; its methods with a body serve
every impl, which cannot replace them. A struct or an enum takes its type
parameters in parentheses, `def Box(T: Type) := struct { value: T };`, and a
type with arguments is written as a call, `Box(i32)`; `&T`, `Fn(i32) -> bool`
and a record type, `{ x: f32 }`, have forms of their own. Type arguments are
written for a type, never for a function or a method: a call's are inferred,
from its arguments or from the type its result is expected to have. Generic
code states what it needs as bounds, `for[S: Shape]`, before the `def` or
`impl` they belong to, on a line of their own by convention, and inside it a
type parameter has its bounds' methods alone. So every method is checked once, where it is
declared, for every type at a time and whether or not anything calls it. Every type
parameter has a bound; `T: Type` asks for nothing, since every type implements
`Type`. An impl's method has the signature its trait declares, with the impl's
type as `Self`; the method's own type parameters correspond by position and
keep their bounds. Two impls that give one type the same trait, or the same
method of its own, are an error where they are declared when every type of one
is a type of the other. A struct's or enum's bounds hold
wherever its type is written: in fields, cases, signatures and impl headers,
checked once with rigid type parameters whether or not anything uses them, and
in bodies. `def Eq := trait: PartialEq {};` makes `PartialEq` a supertrait:
implementing `Eq` requires it, and a bound of `Eq` gives its methods. Proving a
bound that depends on itself is an error. A call looks for the method among
every impl in scope, the type's own before traits'; two that both apply in one
tier, a blanket `for[T: Shape] impl T: Describe { ... }` among them, are an
error. When two traits give a type a method of one name,
`Trait.method(value, ...)` says which is meant. There are no trait objects:
every call is resolved when the caller is specialized.

An enum is one of its cases, each with fields of its own, named as a struct's
are: `def List(T: Type) := enum { Nil, Cons { head: T, tail: &List(T) } };`.
There are no tuples. A case is written with its enum,
`List.Cons { head = 1, tail = &List.Nil }`, or with a dot alone where the place
it is written expects an enum, `.Some { value = 4 }` or `.None`. A `match` arm
tests literals, cases (`List.Cons { head, tail }`, or `.Cons { head, tail }` for
a case of the value's own enum), struct fields (`Point { x, y = 0 }`) and record
fields (`{ x, y = 0 }`), and a bare name binds. Arms are separated by `,`:

```snail
for[S: Shape]
def total(shapes: List(S), sum: i32): i32 = match (shapes) {
    List.Nil => sum,
    List.Cons { head, tail } => total(tail.*, sum + head.area()),
};
```

A field a pattern does not name is not tested, so `List.Cons` alone matches any
`Cons`. A pattern that names a type names it as an expression does, so the type
must be in scope. A match must cover every value, and each arm must be able to
match: one that the arms before it leave nothing for is an error. A `let` binds
by a pattern too, which must match every value of its type:
`{ let Point { x, y } = p; x + y }`.

The grammar is LR(1), written like a yacc grammar for C: a ladder of tiers, one
per precedence level, each an expression of the tier just tighter or one of its
own forms, left-associative, with no precedence annotations and no declared
conflicts. `and` and `or` short-circuit, and bind looser than a comparison.
Bitwise `|`, `^` and `&` bind tighter than a comparison, as in Rust, so
`x & 1 == 0` tests a bit. `if`, `match` and a block are closed forms: each may
be an operand of an operator, or the receiver of `.f()` or `[i]`. Only a closure
runs as far right as it can, so it is no operand of an operator outside
parentheses.

`a == b` compares by value: it calls `a.eq(b)` from the prelude's `PartialEq`,
and `!=` calls `ne`, unless a single instruction compares two primitives. `Eq`,
whose supertrait is `PartialEq`, adds the promise that every value equals itself;
floats are `PartialEq` only. Every struct and enum implements both when its
fields do, field by field, or case then its fields, with each type parameter
held to the trait too, unless an impl of either is written by hand. So a struct
that holds a float is `PartialEq` alone. `string`, spans and arrays compare
their elements, in order, by impls in the prelude. Nothing compares by
identity.

`fmt("first {}, total {}\n", first, total)` is the format's text with each value
in place of its `{}`; `{{` and `}}` are braces. The format is a literal, so its
values are counted when the program is compiled, and the text is built in one
new array however many values there are. A value needs `Display`, whose one
method `display(self): string` numbers, `bool` and `string` have; a type
implements it through its parts,
`def display(self): string = fmt("({}, {})", self.x, self.y);`.
Building text is pure; writing it out is an effect, and goes through an extern.
`a.concat(b)` joins two texts. `<<` and `>>` shift integers.

Parameters, fields and results state their types. A function's result is not
inferred yet: one that answers nothing states `unit`, and `:=` after a
function's parameters is an error. A `let` may leave its type to be inferred.
A body is an expression, and a block holds statements, then its value:
`{ let x = f(); g(x); x + 1 }`. A block with no value is `unit`. The statement
`a;` runs `a` for its effect. Nothing is mutated, so a value `a` computed would
be lost: `a` must be `unit`, and `let _ = a;` drops a value on purpose.
`if (c) { a } else { b }` chooses; with no `else`, the `if` is `unit`, and so
must its block be.

A closure is written as in Rust, `|x: i32| x + k`, and has a type like
`Fn(i32) -> i32`; a parameter's type may come from where the closure is
passed. It copies the values it mentions. A closure cannot name itself, so it is
never recursive, and nothing in the language is ever mutated. Call one with
`f(x)`; a closure held in a field is called as `(p.f)(x)`.

A struct, a record, an enum and an array are values, held inline wherever
their owner is: in a local, in a field, in another value. Copying one copies its
bytes. `&T` is the one pointer: `&e` puts the value of `e` in a box on the heap,
and `p.*` copies it out. A field `p.x`, a method call `p.f()`, an index `p[i]`
and a pattern reach through a box without `.*`. A type that holds itself holds
a box of itself, `def List := enum { Nil, Cons { head: i32, tail: &List } };`;
one that holds itself directly has no size, which is an error.

There is no garbage collector, and nothing to free by hand. Every box, and
every array a span refers to, counts its owners, and the compiler writes every
change to that count. A value moves by default: its last use hands it on, to a
callee, into a new value or to the caller, and counts nothing. A call copies
nothing either: a callee reads a struct, an array or a span where its caller
has it. Only a use
before the last, where the value has to be owned twice, counts one more owner;
and a value handed to nobody is released where it is used no more. Nothing is
mutated, so boxes cannot form a cycle, and a block is freed as soon as its last
owner goes. A type that holds no box costs nothing.

A value with one owner is changed where it is. A box that a `match` takes apart
is rebuilt in the same block by the next `&` of its size in the arm, and
`s.set(i, x)` writes into a span's array when nothing else refers to it: a
function that takes a tree or a span, and is its last user, updates it in
place. Where the value is used again afterwards, the old one is kept and what
changed is copied: the path to a new key in a tree, or a span's array.

A type of size zero, such as `unit`, a struct of nothing but such types, or an
array of none of them, is erased: it is never stored, passed or returned, though
the code that computes it still runs. A function returning `unit` returns
nothing.

The builtin types are the integers `i8`, `i16`, `i32`, `i64`, `u8`, `u16`,
`u32`, `u64` and `usize`, the floats `f32` and `f64`, `bool`, `string` and
`unit`. `usize` is as wide as an address, 32 bits on `wasm32` and 64 on
`wasm64`: array indices and lengths are `usize`. An integer literal is `i32`
and a float literal is `f64`, unless a type is expected where it stands: the
value of an annotated `let`, an argument, a field, a def's body or the other
operand of an operator, and from those inward a block's value, each branch of
an `if` or arm of a `match`, each element of an array, what a box holds and a
closure's body. With nothing expected, the first branch, arm or element says
it for the rest. An operator passes what is expected of it to neither operand:
`let x: f32 = 0.1;` and `x * 2.0` are `f32`, but in `let y: f32 = 1.0 / 3.0;`
both operands are `f64` and the `let` is an error: write `f32(1.0) / 3.0`. A
sign written on a literal is part of it, so `-128` is an `i8` where one is
expected.

Integers wrap around: `+`, `-` and `*` drop the bits that do not fit. `/` and
`%` round toward zero and trap on a zero divisor, and the least value of a signed
type divided by `-1` traps. A shift count is taken modulo the type's width. `-x`
is for signed integers and floats. A primitive type applied to a value converts
it, as in `i64(n)`: a float becomes an integer by rounding toward zero and
saturating at the type's limits, and an integer becomes a narrower one by
dropping the bits that do not fit.

A parameter may stand for a number as well as for a type. A const parameter
states its type, which is `usize` for now: `n: usize`. It is written among the
parameters of a struct or an enum,
`def Matrix(T: Type, rows: usize, cols: usize) := struct { ... };`, or in the
`for[...]` of an impl, a function or a method, and a length is written where it
is used:

```snail
for[T: Label, n: usize]
impl Arr(T, n): Label {
    def label(self): string = labels(self, 0, fmt("{}:", n));
}

for[n: usize]
def sum(values: Arr(i32, n)): i32 = sum_from(values, 0);
```

The impl is for arrays of every length, and `sum` takes one of any length,
which is read off its argument. A length is inferred as a type argument is, so
a function whose length neither its arguments nor its expected result say, as
`for[n: usize] def double(): usize = n * 2;`, cannot be called yet. In a body
the parameter is a `usize` value, and as a length it is no number in
particular, as a type parameter is no type in particular: the body is checked
once, and lowered once for each length it is used at.

`Pod` marks plain old data, as in Rust's bytemuck: a type that is its bytes
and nothing else. Every pattern of bits is one of its values, and no byte of it
is padding or an address. The integers and floats are `Pod`; so is an array of
`Pod` elements, by an impl in the prelude, and a record or a struct with no
parameters whose fields are `Pod` and leave no gap between them, by a rule of
the compiler's. An enum never is. `bool` is not `Pod`, nor is anything that
holds a box, a span or a string. `value.cast(To)`, or `Pod.cast(value, To)`, is
the same bytes as a value of another `Pod` type of the same size:
`1.0.cast(u64)` is the bits of an `f64`, and `n.cast(Arr(u8, 4))` the bytes of a
`u32`, least first. Sizes that differ are an error, reported where a generic
function or method that casts its type parameter is used.

`def tau: f64 = 6.283185307179586;` names a value for the whole module,
between its other definitions. It is worked out when the program is compiled;
one that is not a single number is in the module's data, so reading it copies
nothing and builds nothing, where an array literal in a function is built each
time it is evaluated. For now a const's value is a literal: a number, or an
array or a record of literals, nested as deep as needed. Its type is stated,
and is `Pod`. In a body, a local of the same name (a parameter, a `let` or a
name a pattern binds) comes first, and so does a const parameter.

Recursion is the only loop. A call in tail position does not grow the stack, so
a loop over many values is written as one: it passes what it has so far to the
next call, as `sum` in `examples/arrays_records.snail` does. Any other recursion
is as deep as the stack allows.

A function the runtime supplies is an `extern def`, at the top level or in an
impl, with the name the runtime knows it by. It is called like any other,
`print(fmt("n = {}\n", n))`, and in an impl it can be the method a trait
requires. One that states no result answers `unit`.

```snail
extern def print(text: string) from "snail_runtime__print_utf8";
```

An extern def has the signature of any def, `self` included in an impl, but no
type parameters, and its impl has none either: the runtime supplies one
function, not one for each type. The compiler trusts the declared signature;
instantiation fails on an import the runtime does not supply. The runtime is
handed a scalar as it is and the address of anything else, which it reads in
the program's memory and only borrows; for a result that is not a scalar it is
handed the address to write at.

An array and a span are different things. `Arr(i32, 3)` is an array: three
values, held inline like any value, its length a constant written in the type.
It is on the heap only when it is boxed, `&Arr(i32, 3)`. `Span(i32)` is a
span: a view of some count of values in a boxed array. Both are builtin, and
are written as any generic type is; of the two, only `Arr` takes a number.
An array's value is written in brackets, `[1, 2, 3]`. `a.span()` is a span over
all of an array: it shares the box of a `&Arr(i32, 3)`, and an array held
anywhere else goes into a new box first. Nothing converts one implicitly.
`s.subspan(start, count)` is a span of `count` values from `start`, in the same
box, and traps unless they are all within `s`. Indexing checks an array's
length or a span's count. Both have `len()`, and both compare with `==`.

A span is also the array whose length is known only as the program runs.
`Span(i32).make(count, |i| i32(i * i))` is a span over a new boxed array of
`count` values, the one at each index what the closure answers for it. It is
the one builtin way to make such an array; the rest is written with it, as a
join of two spans is: `Span(i32).make(a.len() + b.len(), |i| if (i < a.len())
{ a[i] } else { b[i - a.len()] })`.

`string` wraps a span of its UTF-8 bytes, `Span(u8)`, which `text.utf8()`
returns without copying. `string.try_from_utf8(bytes)` goes the other way, and copies
nothing either: it is `Option.Some { value = text }`, the text over a span of
bytes, or `Option.None` when they are not well-formed UTF-8. A string literal's
escapes are `\n`, `\r`, `\t`, `\0`, `\\`,
`\"`, and `\u{1F40C}` for the Unicode scalar value in the braces; any other is an
error. A literal's bytes are in the module's data and are never copied or freed.

## The common library

The modules in `src/common` are written in Snail and come with the compiler.
`src/common/utf8.snail` is `common.utf8`, and a program imports it like any
module, `import { common.utf8 { valid } }`. `common` and every name under it are
the library's: no file beside the entry is read for one. A program is compiled with
the library's source, and carries only the functions and methods it reaches.

- `common.prelude` is what every module sees without importing it: `Type`,
  `PartialEq`, `Eq`, `Display` and `Pod`, and their impls for the builtin
  types; `def Option(T: Type) := enum { None, Some { value: T } };`; and the
  methods of builtin types, such as `string.try_from_utf8`. Only the prelude can
  give a builtin type a method, and such a method is in scope everywhere.
- `common.utf8` has `valid(bytes)`: whether bytes are well-formed UTF-8.
- `common.digits` has `signed` and `unsigned`, an integer's decimal digits, and
  `float32` and `float64`, a float's: the fewest digits that read back as the
  same value at its own width, spelled as JavaScript spells a number. This is
  how numbers implement `Display`.
- `common.shortest` finds those digits: `shortest` is Schubfach, for both
  widths. `common.powers` holds the powers of ten it multiplies by, as a const,
  `tens`, which a program carries only if it prints a float.

## Compiler passes

- `__main__.py` reads the command line into a `Config`, and `compiler.py` takes
  the program through the passes below in turn.
- `parser.py` builds the immutable syntax tree of `ast.py` from Tree-sitter's,
  and reads the modules a program imports: the entry's, the prelude, and every
  module their imports reach.
- `scopes.py` declares what each module names, and holds what is known of each
  type: its fields, its size, the impls that apply to it, the methods it has
  (`types.py`).
- `typer.py` is the type rules: a visit function takes the types of a node's
  parts and answers the node's type. It visits nothing itself.
- `hir_lower.py` walks each body once, handing the types of an expression's
  parts to the typer, and builds the typed program of `hir.py`: the language
  as it is written, with the type of every expression and the method every
  call names, `and` and `or` as the `if`s they stand for, and a box that a
  field, an element or a method reads through as the `.*` it stands for.
  Every declaration is lowered where it is written, with its type parameters
  standing for nothing, which reports every type error. Nothing only checks.
  It is written to `<stem>.hir`.
- `mir_lower.py` finds the entry's `main`, and for each function and method a
  call from it reaches works out who owns each value, and writes it into the
  tree of `mir.py`: where a value is handed on, where it counts one more owner,
  where it is let go of, and which arguments a call is only lent. A method is
  still one tree for every type it is called at. It is written to
  `<stem>.mir`.
- `lir_lower.py` starts from that `main` and lowers each function and method a
  call reaches, once per set of type arguments: a type stands in the place of
  each type parameter, every value is laid out in memory, and owning becomes
  counts and frees. What it reports depends on what each type parameter stands
  for: a cast between two sizes, and a generic method or type that grows
  without end (`specialization-limit`). `builtins.py` holds the primitive
  types' representations, operators and conversions.
- `lir.py` is the lowered program: functions whose bodies are expression trees
  over scalars and addresses in one linear memory. It is written to `<stem>.lir`.
- `wasm.py` prints that IR as Wasm text, with the allocator and the counting of
  owners, which are Wasm too: nothing in the runtime allocates.
- `dist.py` assembles and optimizes `<stem>.wat` with Binaryen and writes
  the bundle.

`doc/linear-memory.md` says how values are laid out, how calls pass them on a
stack of frames and still make tail calls, and how owners are counted.

Run `uv run python -m unittest discover -s tests`. Backend execution tests require
Binaryen and Node on `PATH`; otherwise those integration tests are skipped.

## Runtime

`src/snail/snail_runtime_common.mjs` instantiates a program and supplies its
one import, writing text out, which it reads straight from the program's memory.
`snail_runtime_nodejs.mjs` and `snail_runtime_browser.mjs` load the
module and write output for their platform. A bundle copies all three, and
starts the program from `main.mjs` (NodeJS) or an inline script in
`<stem>.html` (a browser).
