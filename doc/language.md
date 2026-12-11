# The Volute Language

A reference for Volute's syntax, type system, memory model, and toolchain.

- [Values, structs, and enums](#values-structs-and-enums)
- [Pattern matching, blocks, and control flow](#pattern-matching-blocks-and-control-flow)
- [Memory model, places, pointers, and `noa`](#memory-model-places-pointers-and-noa)
- [Traits, generics, and `derive`](#traits-generics-and-derive)
- [Primitives, arrays, spans, and text](#primitives-arrays-spans-and-text)
- [Grammar and operator precedence](#grammar-and-operator-precedence)
- [Externs and host interop](#externs-and-host-interop)
- [Modules, exports, and imports](#modules-exports-and-imports)
- [Compiler passes and runtime](#compiler-passes-and-runtime)

## Values, structs, and enums

Structs, enums, and fixed arrays are densely packed value types in
memory (`x86_64`/`aarch64` on native, `wasm32`/`wasm64` on browser). Copying a
value copies its data (`var q = p; q.x = 0`
leaves `p.x` unchanged), and a type that contains itself directly has infinite
size and is rejected. Zero-sized types—`Unit`, empty structs, or arrays of
zero-sized elements—are erased from storage and ABI signatures, though
expressions that produce them still run.

A `struct` declares named fields in braces, optionally followed directly by its
inherent `def` and `extern def` methods (or in a separate `impl T = ...` block
in the same module). Empty declarations omit the braces:

```volute
struct Marker

struct Vec2 { x: Float32, y: Float32 }
  def dot(self, other: Vec2) noa -> Float32 =
    self.x * other.x + self.y * other.y
```

Construct structs by field name (`Vec2 { x = 1.0, y = 2.0 }`, `Marker {}`).
There are no tuples or anonymous records.

An `enum` lists its cases with `|` (each optionally carrying named fields) and
may define inherent methods directly underneath:

```volute
enum Shape
  | Circle { radius: Float32 }
  | Rect { width: Float32, height: Float32 }
  | Empty

  def area(self) noa -> Float32 =
    match self with
      | Shape::Circle { radius } -> 3.14159 * radius * radius
      | Shape::Rect { width, height } -> width * height
      | Shape::Empty -> 0.0
```

Cases are always qualified by their enum name (`Shape::Circle { radius = 2.0 }`,
`Shape::Empty`) in both expressions and patterns.

## Pattern matching, blocks, and control flow

### `match` and `var` patterns

`match` tests literals, enum cases (`List::Cons { head, tail }`), and struct
fields (`Point { x, y = 0 }`). Any field omitted
from a pattern is ignored, so `List::Cons` matches any `Cons`. Types named in
patterns must be in scope. Matches must be exhaustive, and any arm made
unreachable by earlier arms is an error.

`var` also binds by irrefutable pattern and infers its type unless annotated:

```volute
var Point { x, y } = p;
var count: USize = 0;
```

### Blocks

A block is a sequence of `var` bindings or `;`-terminated expressions (whose
results are dropped) followed by a final value expression. Method bodies and
parentheses are blocks; anywhere else—such as an `if` branch, loop body,
argument, or `var` initializer—wrap a multi-statement block in parentheses:

```volute
var big_value =
( var x = 42;
  var y = 44;
  x + y );
big_value
```

Parameters and fields always state their types; a `def` without a return type
returns `Unit`.

### `if`, loops, and `Never`

`if cond then a else b` is an expression and always requires `else`.

`while condition do body` checks `condition` before each iteration; `loop body`
repeats until `break`. Loop bodies take a single closed expression—usually a
parenthesized block—and answer `Unit`:

```volute
while index < values.len() do
( total = total + values[index];
  index = index + 1 );
```

`break` exits the innermost loop and `continue` starts its next iteration. Both
have type `Never` (the uninhabited type, which coerces to any expected type), as
do infinite `loop` expressions without `break` and calls to `-> Never` methods:

```volute
var v = match next with
  | Option::Some { value } -> value
  | Option::None -> break;
```

Every call grows the stack (including tail calls); use loops for unbounded
iteration.

## Memory model, places, pointers, and `noa`

### Pointers

| Type | Kind | Construction / operations |
| --- | --- | --- |
| `&T` | Strong ARC fat pointer `(data, ctrl)` | `&x`, `&p.x`, `&a[i]` (interior pointers retain the root allocation); auto-dereferenced by `.` and `[]`; `*p` dereferences |
| `^T` | Weak ARC pointer | `p.downgrade()`; `.upgrade()` returns `Option<&T>` |
| `*T` | Raw uncounted pointer | `p.raw()`, `s.raw()`, `.offset(n)`, `.addr()`, `*r`; auto-dereferenced by `.` and `[]` |

Taking `&` or `.span()` of a local promotes it to an ARC heap allocation.
Raw pointer places (`*T`) have no control block and cannot be converted to `&T`
or `[]T` (`&(*r)`, `(*r).span()`, and `&self` calls through `*T` are errors).
The coalescing free-list allocator lives in `volute/lib/prelude/heap.volute`
(`Heap`), supports power-of-two alignments, and is checked statically with
`noa`. The runtime reports any leaked allocations after `main` returns.

### Places and `=`

`target = value` assigns to a place—a local, a dereference (`*p`), a span
element, or a field/array element of another place—and answers `Unit`:

```volute
n = n + 1;
p.x = 0;
line.points[i].x = 0;
best = if a > b then a else b;
```

Non-place targets such as `Point { x = 1, y = 2 }.x = 0` or `a = b = c` are
errors. Parentheses around a place preserve its place-ness. Fields are always
read and written through `self` (`self.x`, `self.x = 0`), never by bare name.

### Receivers

- `def f(self, ...)` receives `Self` by value.
- `def f(*self, ...)` receives `*Self` by taking the address of any place
  without ARC heap promotion (and cannot alias into `&Self`).
- `def f(&self, ...)` receives `&Self`, accepting any non-raw expression
  (promoting locals or boxing rvalues onto ARC as needed).

### Static no-allocation (`noa`)

Annotating a `def`, trait method, or `extern def` with `noa` asks the type
checker to verify statically that the function never heap-allocates or calls any
non-`noa` function:

```volute
struct Counter { value: Int32 }
  def inc(*self) noa = self.value = self.value + 1
```

## Traits, generics, and `derive`

A `trait` declares required methods (no body) and optional default methods (with
a body, shared by all impls and not overridable). Traits may declare type
parameters with optional trailing default type arguments (`trait Combine<Rhs = Self, Out = Self>`)
and supertraits (`trait Eq: PartialEq`): implementing a trait requires its
supertraits, and bounding by a trait provides its supertraits' methods. Default
type arguments may reference `Self` and earlier type parameters of the same
trait, and are filled uniformly in bounds, supertraits, impl headers, and
explicit `Trait<Args>::method(...)` calls (omitting `<Args>` in
`Trait::method(...)` infers them from the call).

```volute
trait Named =
  def name(self) -> Text
  def greeting(self) -> Text = self.name()

trait Shout =
  def shout(self) -> Text

for<T: Named>
impl T: Shout =
  def shout(self) -> Text = self.greeting()
```

Empty traits and impls omit `=` (`trait Marker`, `impl Int8: Eq`). An `impl`
without a trait (`impl MyType = ...`) defines inherent methods on any type in
its defining module, equivalent to writing `def` directly beneath `struct` or
`enum`.

### Generics and static dispatch

Type parameters need no bound (`struct Box<T> { value: T }`) and may list one
or more trait bounds (`<T: Display + Eq>`). Generic code can use only methods
granted by its bounds, so every declaration—including struct/enum bounds in
fields, cases, signatures, and impl headers—is type-checked once at declaration
time with rigid type parameters. Cyclic bound proofs and overlapping impls are
rejected where declared.

There are no trait objects: every generic call is monomorphized at
specialization time. Method lookup checks inherent methods first, then in-scope
trait impls; two matching candidates in the same tier are an ambiguity error.
Inherent and trait methods can also be called with uniform function call syntax
(`Type::method(value, ...)` or `Trait::method(value, ...)`). Explicit type
arguments follow `::` on method calls (`x.f::<Int32>(y)`, since `x.f < y`
compares) and `<...>` or `::<...>` on static calls (`T::f<U>()`, `T::f::<U>()`).

### Compile-time value parameters and expressions

Structs, enums, traits, impls, and methods may also take compile-time value
parameters of any integer type or `Bool` (`struct Buf<T, n: USize> { data: [n]T }`).
A value parameter is in scope as a constant of its type inside the declaration
and its method bodies, and can stand as an array length (`[n]T`) or generic
argument (`Buf<Int32, n>`). Value parameters cannot carry trait bounds or
defaults.

Array lengths (`[expr]T`) and value generic arguments (`Buf<Int32, expr>`) accept
either a single value parameter in scope or a closed compile-time scalar
expression—literals, local bindings, `if`/`match`, loops, integer/`Bool`
operators and conversions, and calls to `noa` functions over integers, `Bool`,
and `Unit`. Compile-time evaluation is order-independent across declarations,
checks integer arithmetic and conversions for overflow, and rejects cyclic
calls. Open arithmetic on value parameters (such as `[n + 1]Int32`), aggregates,
floats, strings, non-`noa` functions, and intrinsics including `Mem::size_of`
and `Mem::align_of` are not supported in compile-time expressions.

### Operator overloading, equality, and `derive`

All value operators desugar directly to prelude trait calls (primitive impls
are synthesized by the compiler and inlined to single instructions in MIR):

- `==` / `!=` call `PartialEq::eq` / `PartialEq::ne`; `Eq: PartialEq` adds
  reflexivity (floats implement `PartialEq` only). Nothing compares by identity.
- `<`, `<=`, `>`, `>=` call `PartialOrd::lt` / `le` / `gt` / `ge` (implementing
  `lt` provides the other three); `Ord: PartialOrd + Eq` adds total ordering.
- `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>` call `Add::add`,
  `Sub::sub`, `Mul::mul`, `Div::div`, `Rem::rem`, `BitAnd::bit_and`,
  `BitOr::bit_or`, `BitXor::bit_xor`, `Shl::shl`, and `Shr::shr` (each declared
  with trailing default parameters `<Rhs = Self, Out = Self>`, allowing
  mixed-operand arithmetic like `Vec2: Mul<Float32, Vec2>` and `Float32: Mul<Vec2, Vec2>`).
- Unary `-`, `!`, `~` call `Neg::neg`, `Not::not`, and `BitNot::bit_not` (each
  declared with `<Out = Self>`).

`derive(PartialEq, Eq)` on a `struct` or `enum` generates field-by-field (or
case-then-fields) impls, bounding each type parameter by the derived trait.

## Primitives, arrays, spans, and text

### Primitives and conversions

| Category | Types |
| --- | --- |
| Signed integers | `Int8`, `Int16`, `Int32`, `Int64` |
| Unsigned integers | `UInt8`, `UInt16`, `UInt32`, `UInt64`, `USize` (32-bit on `wasm32`, 64-bit on `x86_64`, `aarch64`, and `wasm64`) |
| Floating-point | `Float32`, `Float64` |
| Other | `Bool`, `Unit`, `Never` |

Literals default to `Int32` and `Float64` unless standing where an expected
type is known—an annotated `var`, return expression, argument, field, the other
operand of a binary operator, or inside value-preserving unary/binary
expressions (`var x: Float32 = 1.0 / 3.0` infers `Float32` for both literals).
A leading sign is part of the literal, so `-128` fits `Int8`.

Integer `+`, `-`, and `*` wrap modulo bit width. `/` and `%` round toward zero
and trap on a zero divisor or `MIN / -1`. Shift counts (`<<`, `>>`) are taken
modulo the type's width. Unary `-` applies to signed integers and floats; `~` to
integers; `!` to `Bool`. Apply a primitive type name to convert explicitly
(`Int64(n)`): float-to-int truncates toward zero and saturates; narrowing
integers drop high bits.

### Arrays and spans

`[N]T` is a fixed-length array whose count `N` (a `USize` value parameter or
compile-time expression) is part of the type. `[]T` is a
bounds-checked span over elements of an array or a heap-allocated buffer. Call
`xs.span()` explicitly to create a span over an array, `Span::alloc(count, fill)`
to allocate a runtime-sized ARC-backed span of `count` elements initialized from
`fill`, `s.subspan(start, count)` to slice it (trapping if out of bounds), and
`.len()` for its `USize` length. Spans compare by element with `==`; compare
arrays via `a.span() == b.span()`.

### Text and formatting

`Text` (defined in `volute/lib/prelude/text.volute`) is an immutable UTF-8
wrapper over `[]UInt8`. String literals live in static data with zero heap
allocation (`ctrl = 0`). `.len()` and `.byte(i)` inspect bytes without copying,
`.utf8()` returns a fresh mutable `[]UInt8` copy, and `.concat(other)` joins two
texts. Valid escapes are `\n`, `\r`, `\t`, `\0`, `\\`, `\"`, and `\u{1F41A}` for
Unicode scalar values.

`fmt("first {}, total {}\n", first, total)` requires a string literal format
(`{{` and `}}` escape braces), checks argument count at compile time, formats
values via `Display::display(self) -> Text` (implemented by numbers, `Bool`, and
`Text`), and builds the result in one allocation.

`include_str("shader.wgsl")` reads a UTF-8 file relative to the including source
file at compile time and embeds its contents as a static `Text` value with zero
heap allocation (so it is allowed in `noa` functions).

## Grammar and operator precedence

Volute's grammar is conflict-free LR(1) structured as a precedence ladder (like
ANSI C's yacc grammar; see `doc/c-grammar/`). Binary operators are
left-associative:

| Tier | Operators | Notes |
| --- | --- | --- |
| 1 (tightest) | `.`, `::`, `[]`, `()`, `::<T>` | Qualification, postfix access, and calls |
| 2 | `-`, `!`, `~`, `&`, `*` | Unary prefix |
| 3 | `*`, `/`, `%` | Multiplicative |
| 4 | `+`, `-` | Additive |
| 5 | `<<`, `>>` | Bitwise shift |
| 6 | `&` | Bitwise AND (tighter than comparison: `x & 1 == 0`) |
| 7 | `^` | Bitwise XOR |
| 8 | `\|` | Bitwise OR (`a \| b == c`) |
| 9 | `<`, `<=`, `>`, `>=` | Relational |
| 10 | `==`, `!=` | Equality |
| 11 | `and` | Short-circuiting logical AND |
| 12 | `or` | Short-circuiting logical OR |
| 13 (loosest) | `=` | Place assignment |

A `match` arm body accepts expressions up to bitwise XOR (`^`) and loops
directly; wrap looser forms (`|`, comparisons, `and`, `or`, `=`, `if`, nested
`match`, or blocks) in parentheses. `if` and `match` extend as far right as
possible (until `;` or `)`), so use parentheses when placing either as an
operator operand or receiver.

## Externs and host interop

Use prefix `cfg(...)` attributes before a top-level `struct`, `enum`, `trait`,
`impl`, or `import` group to select definitions for a build. `host` comes from
`--target` (`native` or `browser`), and `arch` comes from `--arch` (`x86_64`,
`aarch64`, `wasm32`, or `wasm64`). The default host is `native` with the
machine's native architecture (or `wasm32` for `browser`). Comma-separated
predicates (and multiple stacked `cfg(...)` attributes) must all match. To gate
individual methods on a type, place them in a `cfg(...) impl` block:

```volute
struct Clock

cfg(host = browser)
impl Clock =
  extern def now() noa -> Float64 from "performance_now"

cfg(host = native)
impl Clock =
  extern def now() noa -> Float64 from "native_now"
```

Place `cfg(...)` directly before each top-level declaration (and before
`derive(...)` on a `struct` or `enum`). A guard on a `struct` or `enum` also
covers its inline methods and derived impls. The parser parses every alternative
into the AST, and elaboration validates every `cfg(...)` predicate before
filtering and dropping modules unreachable through active imports. An inactive
declaration can mention a type specific to another host or use `include_str` on
a file absent from this build, and an inactive `cfg(...)` import group can name
a module absent from disk or containing host-specific code. The usual
duplicate-name and impl coherence rules apply to the active declarations.

Runtime-provided functions are declared as `extern def` inside a `struct` or
non-generic `impl` and can satisfy trait requirements:

```volute
struct Print
  extern def print(text: Text) noa from "volute_runtime__print_utf8"
```

Extern methods cannot have type parameters, and the compiler trusts their
declared signatures (missing imports fail at instantiation).

Compiler-supplied intrinsics use the parallel `intrinsic def` form (allowed
only in the standard library namespaces `prelude` and `std`), which may take
type parameters and binds to built-in compiler lowering rather than a host import:

```volute
struct Mem
  intrinsic def size_of<T>() noa -> USize from "size_of"
```

Opaque host handles—represented in the C ABI as `VoluteHostRef` (`{ void *value; void (*release)(void *); }`) with ARC lifetime
tracking—are declared as `struct extern GpuBuffer`. They have no fields or type
parameters, cannot be constructed directly in Volute, and pass their `void *`
handle directly across `extern def` calls (`Option<GpuBuffer>` bridges
symmetrically to nullable `void *` in parameters and nullable `VoluteHostRef` in
return types).

## Modules, exports, and imports

Each `.volute` file is a module:

- **Library modules** live under `src/` relative to the current working
  directory, named by path without `.volute`: `src/geo/points.volute` is
  `geo.points`, and `src/geo.volute` is `geo` (with submodules under
  `src/geo/`).
- **Entry-point scripts** (such as `examples/*.volute` or `app/*.volute`) are
  passed by path to `volute build` / `volute run` and cannot be imported.
- **Standard library namespaces** (`prelude`, `std`, and their submodules) are
  reserved and loaded from `volute/lib/`. The prelude
  (`volute/lib/prelude.volute`) is imported automatically by every module and
  exports `Option`, `Span`, `SpanIterator`, `Text`, `Display`, `Iterator`,
  `Index`, `IndexMut`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, and the operator
  traits (`Add`, `Sub`,
  `Mul`, `Div`, `Rem`, `Neg`, `Not`, `BitNot`, `BitAnd`, `BitOr`, `BitXor`,
  `Shl`, `Shr`). Spans provide `xs.iter() -> SpanIterator<T>` implementing
  `Iterator<T>`.

A file begins with an optional `export` list (which may re-export imported
symbols), an optional `import` block, and then its declarations:

```volute
export { Point, Area }
import {
  geo.shapes { Circle }
}
```

### Bundles and coherence

Exporting a struct, enum, or trait exports its bundle (the declaration and its
associated impls). Inherent methods belong to their type; trait impls belong to
their trait, so a trait's methods are in scope wherever the trait is imported.
Every inherent `impl` must be written in the module that declares its type.
A trait `impl` must be written in the module that declares its trait, or else a
local type must appear in the target type or trait arguments before any type
parameter (the RFC 1023 orphan rule), ensuring every module sees a consistent
set of impls. Method calls only consider impls in scope at the call site.

## Compiler passes and runtime

### Compiler pipeline

- `volute/parser.py` — parses a module graph (including the prelude) from
  Tree-sitter parse trees and desugars surface syntax (`while`, `if`, `and`,
  `or`, `;`, operators, `fmt`, `include_str`, inline `def`s, `derive`) into
  the minimal core `ast.Program` (`volute/ast.py`).
- `volute/formatter.py` — formats `.volute` source directly from Tree-sitter
  CSTs, preserving comments and magic trailing commas without polluting `ast.py`.
- `volute/tir.py` — elaborates `ast.Program -> tir.Program`, synthesizing
  primitive operator impls and resolving modules, bounds, impls, places, `noa`
  constraints, escape sets, and pattern decision trees once.
- `volute/mir.py` — monomorphizes `tir.Program`, computes packed linear-memory
  layouts, structural `ArcPlan`s, and resolved extern ABIs, lowers function
  bodies to ANF structured MIR with explicit ARC ownership (`mir.Program`), and
  statically verifies balanced ARC ownership on every path (`mir.verify`).
- `volute/c.py` — emits portable C11 and a C ABI header from `mir.Program`
  (without importing `tir`), with typed aggregate result structs, ARC helpers,
  and `VoluteHostRef` host bridges.
- `volute/dist.py` — writes `.c`, `.h`, and `build.ninja`, invokes `ninja` with
  `clang`/`gcc` (native) or `emcc` (browser), and drives `volute build` /
  `volute run`.

### C runtimes

Two C11 runtime libraries live under `volute/runtime/`, sharing
`volute_runtime.h` and `volute_runtime_core.c` (tracked aligned heap allocation
and leak reporting) plus `volute_main.c` (executable entry point):

- `volute_runtime_native.c` — native stdout UTF-8 output.
- `volute_runtime_browser.c` — Emscripten C runtime using `EM_JS` for UTF-8
  output to `Module.voluteWrite` / stdout.
