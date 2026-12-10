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
linear memory (`wasm32` by default, or `wasm64` via `--arch wasm64`). Copying a
value copies its data (`var q = p; q.x <- 0`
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
( total <- total + values[index];
  index <- index + 1 );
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
The `Heap` implementation in `volute/lib/prelude/heap.volute` selects either
the direct Wasm coalescing free-list allocator or the C allocator. Both support
power-of-two alignments. The runtime reports leaked allocations after `main`
returns.

### Places and `<-`

`target <- value` assigns to a place—a local, a dereference (`*p`), a span
element, or a field/array element of another place—and answers `Unit`:

```volute
n <- n + 1;
p.x <- 0;
line.points[i].x <- 0;
best <- if a > b then a else b;
```

Non-place targets such as `Point { x = 1, y = 2 }.x <- 0` or `a <- b <- c` are
errors. Parentheses around a place preserve its place-ness. Fields are always
read and written through `self` (`self.x`, `self.x <- 0`), never by bare name.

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
  def inc(*self) noa = self.value <- self.value + 1
```

## Traits, generics, and `derive`

A `trait` declares required methods (no body) and optional default methods (with
a body, shared by all impls and not overridable). Traits may declare supertraits
(`trait Eq: PartialEq`): implementing `Eq` requires `PartialEq`, and bounding by
`Eq` provides `PartialEq`'s methods.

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

### Operator overloading, equality, and `derive`

All value operators desugar directly to prelude trait calls (primitive impls
are synthesized by the compiler and inlined to single instructions in MIR):

- `==` / `!=` call `PartialEq::eq` / `PartialEq::ne`; `Eq: PartialEq` adds
  reflexivity (floats implement `PartialEq` only). Nothing compares by identity.
- `<`, `<=`, `>`, `>=` call `PartialOrd::lt` / `le` / `gt` / `ge` (implementing
  `lt` provides the other three); `Ord: PartialOrd + Eq` adds total ordering.
- `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>` call `Add::add`,
  `Sub::sub`, `Mul::mul`, `Div::div`, `Rem::rem`, `BitAnd::bit_and`,
  `BitOr::bit_or`, `BitXor::bit_xor`, `Shl::shl`, and `Shr::shr`.
- Unary `-`, `!`, `~` call `Neg::neg`, `Not::not`, and `BitNot::bit_not`.

`derive(PartialEq, Eq)` on a `struct` or `enum` generates field-by-field (or
case-then-fields) impls, bounding each type parameter by the derived trait.

## Primitives, arrays, spans, and text

### Primitives and conversions

| Category | Types |
| --- | --- |
| Signed integers | `Int8`, `Int16`, `Int32`, `Int64` |
| Unsigned integers | `UInt8`, `UInt16`, `UInt32`, `UInt64`, `USize` (32-bit on `wasm32`, 64-bit on `wasm64`) |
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

`[N]T` is a fixed-length array whose count `N` is part of the type. `[]T` is a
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
| 13 (loosest) | `<-` | Place assignment (one token; `n < -1` with space compares) |

A `match` arm body accepts expressions up to bitwise XOR (`^`) and loops
directly; wrap looser forms (`|`, comparisons, `and`, `or`, `<-`, `if`, nested
`match`, or blocks) in parentheses. `if` and `match` extend as far right as
possible (until `;` or `)`), so use parentheses when placing either as an
operator operand or receiver.

## Externs and host interop

Use `cfg(...)` on a struct, enum, trait, impl, or method to select its definition
for a build. `host` is the execution host selected by `--target` (`nodejs`,
`browser`, or `native`). `arch` is the target architecture (`wasm32`, `wasm64`,
`x86_64`, or `aarch64`). `backend` comes from `--backend` (`wasm` or `c`).
Comma-separated tests must all match. With no options the compiler builds
direct Wasm32 for NodeJS. Selecting native uses C and the machine's architecture.
Selecting C alone defaults to native.

```volute
struct Clock
  extern def now() noa -> Float64 cfg(host = browser) from "performance_now"

  extern def now() noa -> Float64 cfg(host = nodejs) from "node_now"
```

Write the clause after the declaration's signature, before its fields, cases,
body, or `from` clause. A guard on a type or impl covers its methods. The parser
checks the syntax of every alternative and builds definitions only for matching
items. An inactive method can mention a type specific to another host or use
`include_str` on a file absent from this build. The usual duplicate-name and
impl coherence rules apply to the selected declarations.

Module import and export lists apply to every build. To expose a common name,
give it an active definition for each supported configuration, as with
`Clock::now` above. Shared extern signatures can omit the guard entirely.
Only externs reachable from emitted code become Wasm imports.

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
type parameters and binds to built-in Wasm lowering rather than a host import:

```volute
struct Mem
  intrinsic def size_of<T>() noa -> USize from "size_of"
```

Opaque host handles—backed by a Wasm `externref` table slot with ARC lifetime
tracking—are declared as `struct extern GpuBuffer`. They have no fields or type
parameters, cannot be constructed directly in Volute, and pass their underlying
`externref` directly across `extern def` calls (`Option<GpuBuffer>` bridges
symmetrically to nullable `externref` in both parameters and return types).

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
  exports `Option`, `Span`, `Text`, `Display`, `PartialEq`, `Eq`,
  `PartialOrd`, `Ord`, and the operator traits (`Add`, `Sub`, `Mul`, `Div`,
  `Rem`, `Neg`, `Not`, `BitNot`, `BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr`).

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
Every `impl` must be written in the module that declares either its type or its
trait, ensuring every module sees a consistent set of impls. Method calls only
consider impls in scope at the call site.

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
- `volute/wasm.py` — encodes `mir.Program` (without importing `tir`) directly
  to a Wasm32 or Wasm64 linear-memory `.wasm` binary with liveness-colored
  shadow stack frames, ARC glue, externref thunks, and leak exports.
- `volute/dist.py` — emits runnable NodeJS and browser bundles and drives
  `volute build` / `volute run`.
- `volute/c.py` emits a self-contained C11 translation unit and a host header
  from the same MIR. `volute/c_dist.py` compiles it with Clang or Emscripten.

### C runtime and host ABI

C builds use native pointer-width addresses. MIR supplies each field offset,
array stride, enum tag, and ARC operation. Generated code accesses packed
storage with `memcpy`, checks bounds and integer division, and preserves
integer wraparound and saturating float-to-integer conversion. The frontend
applies the same `noa` analysis to each backend. The C heap uses aligned libc
allocations and records live blocks for leak reporting. The direct Wasm heap's
linear-memory page and free-list operations belong to its Wasm-specific impl.

A synchronous extern links to a C identifier. The generated header declares
the referenced host functions and the exported entry points. Integer register
values use `uint32_t` and `uint64_t` bit patterns, including sign-extended
narrow signed values. Floating-point parameters and results use `float` and
`double`. Pointer-width integers carry addresses. Aggregates are passed by
address. An aggregate result takes caller-provided storage as its first
argument. Unit values occupy no argument or result slot.

An extern parameter of type `struct extern` is a borrowed `void *`.
The corresponding return type is `VoluteHostRef`, with a host pointer
and a release callback. The runtime calls `release(value)` when the last
strong reference to that boxed result goes away. A null callback is valid for
an object with independent lifetime. `Option<Handle>` represents `None` with
a null host pointer. Returning null for a required handle traps.

A non-null result transfers one host reference to the program. Adapters
that return an existing resource must supply a reference for each transfer.
Aggregate arguments are borrowed for the duration of the call. Native raw
pointers must address live storage of sufficient size, including during host
calls that access the pointed-to bytes.

Link a native `--library` archive with a C driver and `-lm`. Include the
generated header and implement its host imports. For a synchronous entry, call
`volute_run()` to discard the result or `volute_main(...)` to receive it.
For an aggregate return the header defines an aligned `volute_main_result`.
Pass its address as the first argument. The caller owns the result. For a
result containing ARC references, call the generated destructor once after use.

```c
volute_main_result value;
volute_main((uintptr_t)&value);
/* Read the result from value.bytes. */
volute_main_drop_result(&value);
```

`volute_report_leaks()` prints live allocations to stderr and returns their
count. The default executable reports leaks after the program completes.
Browser builds provide an HTML entry point, Emscripten loader, and Wasm binary.

An extern with a `callback:` link name suspends its task, for example
`extern def read_pixel() -> UInt32 from "callback:read_pixel"`. The C adapter
receives a single-shot ticket as its first parameter. Every Volute caller
uses an ordinary call. A suspending entry exports `volute_main_start`, which
queues an invocation on a host-owned scheduler. The default native executable
waits for a completion signal. The Emscripten executable returns to the host
event loop between batches of work. See the [continuation ABI](continuations.md)
for ownership, cancellation, and a runnable browser WebGPU example.

### TypeScript runtime

The runtime lives under `runtime/src/` (`volute_runtime.ts`,
`volute_runtime_nodejs.ts`, `volute_runtime_browser.ts`) and compiles via `make`
into `volute/runtime/` (`.js` + `.d.ts`). `ProgramImports` supplies core
linear-memory helpers and WebGPU bindings on both NodeJS (`webgpu`/Dawn) and
browsers, using `Function.prototype.call.bind` for hot WebIDL calls and JSPI
(`WebAssembly.Suspending` / `WebAssembly.promising`) for async host calls.
`BrowserProgramImports` adds DOM, `<canvas>`, and `requestAnimationFrame`
bindings. NodeJS bundles emit `main.mjs`, `package.json` (with `npm run sea`
using Node 26's `--build-sea` to package `.wasm` and `dawn.node`), and
`build-sea.mjs`; browser bundles emit `<entry>.html`.
