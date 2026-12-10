# `volute`

A tiny, portable, and versatile object-oriented programming language.

Development targets Python 3.14 only. Run `make` to generate the parser, install
dependencies into the virtual environment, and check the code. The default
target depends on `sync` and `check`; `check` also depends on `sync` and runs Ruff
linting, verifies formatting, and runs strict Basedpyright type checking. Both
explicit and inferred `Any` are reported as errors.

Run `make format` to format Python files, or `uv run ruff check --fix .` to apply
safe lint fixes. Modernization fixes that Ruff considers unsafe require manual
review before applying `--unsafe-fixes`. Run `make typecheck` for type checking
alone. Ruff enforces modern syntax where it has a rule; it does not require
every construct to be a feature introduced in Python 3.14.

## Compile and run

Node 26+ runs compiled NodeJS bundles on standard Wasm32 linear memory with
JSPI and WebGPU (`webgpu` / Dawn); no external Wasm assembler or optimizer is
required. The compiler takes a source file and the struct containing a
zero-argument static `main` method:

```sh
uv run volute build examples/hello_world.volute HelloWorld
uv run volute run examples/hello_world.volute HelloWorld
uv run volute build examples/hello_world.volute HelloWorld --target browser
```

Outputs are written under `build/volute/` (`.ast`, `.wasm`, the runtime
modules, and the entry point). `build` prints the generated entry point. `run`
builds and executes NodeJS bundles, or serves browser bundles over localhost and
opens the browser (Ctrl-C to stop). Targets are `nodejs` (the default) and
`browser`. `-O0` (the default) emits `.wasm` without running `wasm-opt`; passing
`-O1`..`-O4`, `-Os`, or `-Oz` forwards `-O<level>` to `wasm-opt` (requires
Binaryen's `wasm-opt` on `PATH`).

## The language

Each file is a module. Library modules live under `src/` relative to the current
working directory, named by their path without `.volute`: `src/geo/points.volute`
is `geo.points`, and `src/geo.volute` is `geo` (with any submodules under
`src/geo/`). Entry-point scripts (for example under `app/` or `examples/`) are
passed by file path to `volute build` or `volute run` and cannot be imported. A
file starts with what it exports (including re-exports of imported symbols),
then what it imports, then its definitions. A file that exports or imports
nothing leaves that clause out.

```volute
export { Point, Area }
import {
  geo.shapes { Circle }
}
```

Exporting a struct, enum or trait exports its bundle: the declaration and the
impls under it. Every impl of a trait is under the trait, wherever it is
written, so a trait's methods are in scope wherever the trait is; a type's own
methods are under the type. A call finds methods only among the impls in scope
where it is written. An impl must be in the module that declares its type or its
trait, so every module sees the same impls of a trait. Compiler standard library
modules (`prelude`, `std`, and their submodules) are reserved namespaces loaded
from `volute/lib/`. The prelude (`volute/lib/prelude.volute` and
`volute/lib/prelude/`) is imported whole by every module using the same module
loader as user code.

A struct is its fields, written in braces like a record type, `struct Vec2 {
x: Float32, y: Float32 }`, optionally followed directly by its own `def` and
`extern def` methods. `impl Point: Shape =` implements a trait; every `impl`
names a trait (except prelude built-in pointer/span types). What has
nothing in it is written without the braces or the `=`: `struct Marker`,
`trait Any`, `impl Int8: Eq`. A value of a struct with no fields is still
`Marker {}`. A trait's
methods without a body are required of each impl; its methods with a body serve
every impl, which cannot replace them. Generic code states what it needs as
bounds, `def total<S: Shape>(shape: S)`, and inside it a type parameter has its
bounds' methods alone. So every method is checked once, where it is declared,
for every type at a time and whether or not anything calls it. Every type
parameter has a bound; `T: Any` asks for nothing, since every type implements
`Any`. An impl's method has the signature its trait declares, with the impl's
type as `Self`; the method's own type parameters correspond by position and
keep their bounds. Two impls that give one type the same trait, or the same
method of its own, are an error where they are declared when every type of one
is a type of the other. A struct's or enum's bounds hold
wherever its type is written: in fields, cases, signatures and impl headers,
checked once with rigid type parameters whether or not anything uses them, and
in bodies. `trait Eq: PartialEq` makes `PartialEq` a supertrait: implementing
`Eq` requires it, and a bound of `Eq` gives its methods. Proving a bound that
depends on itself is an error. A call looks for the method among every impl in
scope, the type's own before traits'; two that both apply in one tier, a blanket
`for<T: Shape> impl T: Describe` among them, are an error. When two traits give
a type a method of one name, `Trait.method(value, ...)` says which is meant.
There are no trait objects: every call is resolved when the caller is
specialized.

An enum is one of its cases, each introduced by `|` with fields of its own,
named as a struct's are, and may carry its own methods directly underneath:
`enum List<T: Any> | Nil | Cons { head: T, tail: &List<T> }`. There are no
tuples. A case is written with its enum, `List.Cons { head = 1, tail = &List.Nil }`,
in expressions and in `match` arms, which test literals, cases
(`List.Cons { head, tail }`), struct fields (`Point { x, y = 0 }`) and record
fields (`{ x, y = 0 }`) and bind names. A field a pattern does not name is not
tested, so `List.Cons` alone matches any `Cons`. A
pattern names a type as an expression does, so the type must be in scope. A
match must cover every value, and each arm must be able to match: one that the
arms before it leave nothing for is an error. A `var` binds by a pattern too,
which must match every value of its type: `var Point { x, y } = p; x + y`.

The grammar is LR(1), written like a yacc grammar for C: a ladder of tiers, one
per precedence level, each an expression of the tier just tighter or one of its
own forms, left-associative, with no precedence annotations and no declared
conflicts. `and` and `or` short-circuit; they bind tighter than `|` and looser
than a comparison. `&` and `^` bind tighter than a comparison, so `x & 1 == 0`
tests a bit. `if` and `match` run as far right as they can, so neither is
an operand of an operator or a receiver of `.f()` or `[i]` outside parentheses:
an expression may end in one, which runs until a `;`. Bitwise `|` binds loosest
but for `<-`, and a match arm's body has no bare bar, so a bar after it starts
the next arm: write `| A -> (x | y)`. A match inside any arm is written in
parentheses. Explicit type arguments of a method follow `::`, as in
`x.f::<Int32>(y)`, since `x.f < y` compares; a static call keeps `T.f<U>()`.

`a == b` compares by value: it calls `a.eq(b)` from the prelude's `PartialEq`,
and `!=` calls `ne`, unless a single instruction compares two primitives. `Eq`,
whose supertrait is `PartialEq`, adds the promise that every value equals itself;
floats are `PartialEq` only. `derive(PartialEq, Eq)` before a struct or enum
writes these impls: field by field, or case then its fields, with each type
parameter bounded by the trait too. `Text` and spans compare their elements; an
array compares through its span, `a.span() == b.span()`, until a type parameter
can stand for its length. Nothing compares by identity.

`fmt("first {}, total {}\n", first, total)` is the format's text with each value
in place of its `{}`; `{{` and `}}` are braces. The format is a literal, so its
values are counted when the program is compiled, and the text is built in one
new array however many values there are. A value needs `Display`, whose one
method `display(self) -> Text` numbers, `Bool` and `Text` have; a type implements
it through its parts: `def display(self) -> Text = fmt("({}, {})", x, y)`.
Building text is pure; writing it out is an effect, and goes through an extern.
`a.concat(b)` joins two texts. `<<` and `>>` shift integers.

A block is a chain of statements, each a `var` binding or an expression ended
by `;`, then a value. A binding's names are in scope for the rest of its block,
and `e;` runs `e` and drops what it answers, whatever its type, as in
`Print.print(text);`. A def's body is a block, and so is the inside of
parentheses; anywhere else, such as a branch, an argument or the value a `var`
binds, a block is written in parentheses:

```volute
var big_value =
( var x = 42;
  var y = 44;
  x + y );
big_value
```

`target <- value` sets a place — a local, a dereference (`*p`), a span element,
or a field or array element of another place — as in `n <- n + 1`, `p.x <- 0`,
`a[i] <- v`, `*r <- 0` or `line.points[i].x <- 0`, and answers `Unit`. `<-` is
the loosest operator, and the value it sets may end in an `if` or a `match`:
`best <- if a > b then a else b`. Its target is any operand, checked to be a
place (parentheses around a place remain a place), so non-place values such as
`Point { x = 1, y = 2 }.x <- 0` or `a <- b <- c` are errors, and `<-` is one
token wherever an operator may stand: `n < -1`, with a space, compares.

Structs, records, enums and fixed arrays are densely packed value types in
linear memory: `var q = p; q.x <- 0;` leaves `p.x` unchanged, and a type that
holds itself directly has infinite size. Three pointer types provide shared and
raw indirection: `&T` is a strong reference-counted fat pointer `(data, ctrl)`
supporting interior pointers (`&p.x`, `&a[i]`) that retain the root allocation;
`^T` is a weak pointer (`^p`) whose `.upgrade()` returns `Option<&T>`; `*T` is
a raw uncounted pointer (`p.raw()`, `s.raw()`, `.offset(n)`, `.addr()`). Taking
the address or span of a local promotes it to an ARC heap allocation. `.` and
`[]` auto-dereference `&T` and `*T`; a method declared `def f(*self, ...)`
receives `*Self` by taking the address of any place without ARC heap promotion
(and cannot be aliased into `&Self`), while `def f(&self, ...)` receives `&Self`
and requires a local or ARC-backed place. The coalescing free-list heap
allocator lives in `volute/lib/prelude/heap.volute` (`Heap`), supports
power-of-two alignments, and is checked statically via `noa`; the runtime
reports any leaked allocations after `main` returns. A `def` (or trait/`extern`
method signature) annotated `noa`, e.g.
`def dot(self, other: Vec2) noa -> Float32 = ...`, is statically verified by the
type checker never to heap-allocate or call non-`noa` functions. A field is set
through `self`, as `self.x <- 0`, not by its bare name.

Parameters and fields state their types. A `var` may leave its type to be
inferred; a method that states no result returns `Unit`.

A type of size zero, such as `Unit`, a struct of nothing but such types, or an
array of none of them, is erased: it is never stored, passed or returned, though
the code that computes it still runs. A function returning `Unit` returns
nothing.

Targets are 32-bit, and `USize` is their size: array indices and lengths are
`USize`. A literal's type is never inferred through an expression. An integer
literal is `Int32` and a float literal is `Float64`, unless the literal itself
stands where a type is stated: the value of an annotated `var`, an argument, a
field, or the other operand of an operator. So `var x: Float32 = 0.1` and
`x * 2.0` are `Float32`, but in `var y: Float32 = 1.0 / 3.0` both operands are
`Float64` and the `var` is an error: write `Float32(1.0) / 3.0`. A sign written
on a literal is part of it, so `-128` is an `Int8` where one is expected.

Integers wrap around: `+`, `-` and `*` drop the bits that do not fit. `/` and
`%` round toward zero and trap on a zero divisor, and the least value of a signed
type divided by `-1` traps. A shift count is taken modulo the type's width. `-x`
is for signed integers and floats. A primitive type applied to a value converts
it, as in `Int64(n)`: a float becomes an integer by rounding toward zero and
saturating at the type's limits, and an integer becomes a narrower one by
dropping the bits that do not fit.

`while condition do body` runs its body while the condition holds, testing it
before each round, and `loop body` runs its body until a `break`. `break` leaves
the innermost loop and `continue` starts its next round, so a `while` tests its
condition again. A loop's body is one closed expression, as a rule a block in
parentheses, as `sum` in `examples/arrays_records.volute` writes it:

```volute
while index < values.len() do
( total <- total + values[index];
  index <- index + 1 );
```

A loop answers `Unit`. `break` and `continue` answer `Never`, the type with no
values, which stands for any type, since control does not go on from it:
`var v = match next with | Some { value } -> value | None -> break;`. A `loop`
that no `break` leaves is `Never` too, and so is a call to a method that answers
it: `def serve() -> Never = loop (...)`. Every call grows the stack, in tail
position too, so recursion is as deep as the stack allows; a loop is not.

A method the runtime supplies is an `extern def` under a struct (or in an
`impl` block), with the name the runtime knows it by. It is called like any
method, `Print.print(fmt("n = {}\n", n))`, and it can be the method a trait
requires.

```volute
struct Print
  extern def print(text: Text) from "volute_runtime__print_utf8"
```

An extern def has the signature of any def, `self` included, but no type
parameters, and its impl has none either: the runtime supplies one function,
not one for each type. The compiler trusts the declared signature; instantiation
fails on an import the runtime does not supply. An opaque host handle (backed
by a Wasm `externref` table slot and ARC lifetime tracking) is declared as
`struct extern GpuBuffer`; it has no fields or type parameters, cannot be
constructed directly, and passes its underlying `externref` directly across
`extern def` boundaries.

`[3]Int32` holds three values, its length a constant written in the type.
`[]Int32` is a span: a view of some count of values held by an array.
`xs.span()` makes one over all of an array; nothing converts one implicitly.
`s.subspan(start, count)` is a span of `count` values from `start`, over the
same array, and traps unless they are all within `s`. Indexing a span checks
its count. Both have `len()`; spans compare with `==`.

`Text` is an immutable UTF-8 struct defined in `volute/lib/prelude/text.volute`
wrapping `[]UInt8`,
whose literals live in static data with zero heap allocation (`ctrl = 0`);
`text.len()` and `text.byte(i)` inspect its bytes without copying, and
`text.utf8()` returns a fresh mutable `[]UInt8` copy. A string literal's escapes are
`\n`, `\r`, `\t`, `\0`, `\\`, `\"`, and `\u{1F41A}` for the Unicode scalar value
in the braces; any other is an error. The JS runtime reads and writes UTF-8
directly over exported linear memory.

## Compiler passes

- `parser.py` parses a module graph (including `volute/lib/prelude.volute` and
  `volute/lib/prelude/`) into the immutable `ast.Program` of `ast.py` from
  Tree-sitter's parse trees.
- `tir.py` defines the typed IR and `elaborate()`s `ast.Program -> tir.Program`,
  resolving every module, declaration, bound, impl, `noa` constraint, escape
  set, and pattern decision tree once.
- `wasm.py` lowers `tir.Program` directly to a Wasm32 linear-memory `.wasm`
  binary with densely packed value layouts, a shadow stack, ARC
  retain/release/drop glue, and leak exports (using `prelude.heap.Heap` for
  aligned allocation).
- `dist.py` writes the bundle and runs it on NodeJS or serves it to a browser.

Run `make test` (or `uv run pytest tests/`). Backend execution tests require
Node on `PATH`; otherwise those integration tests are skipped.

## Runtime

The runtime is written in TypeScript under `runtime/src/` (`volute_runtime.ts`,
`volute_runtime_nodejs.ts`, `volute_runtime_browser.ts`) and compiled by `make`
into `volute/runtime/` (`.js` + `.d.ts`, including `volute_runtime.d.ts`).
`ProgramImports` covers core linear-memory helpers and WebGPU bindings on both
NodeJS (via `webgpu`/Dawn) and browsers, using `Function.prototype.call.bind`
for hot-path WebIDL calls and JSPI (`WebAssembly.Suspending` /
`WebAssembly.promising`) for async host calls; `BrowserProgramImports` extends
it with minimal DOM, `<canvas>`, and `requestAnimationFrame` bindings. A NodeJS
bundle emits `main.mjs`, `package.json` (including an `npm run sea` script using
Node 26's `--build-sea` to bundle both `.wasm` and `dawn.node`), and
`build-sea.mjs`; a browser bundle emits `<entry>.html`.
