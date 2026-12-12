# The Volute Language

A reference for Volute's syntax, type system, memory model, and toolchain.

- [Values, structs, and enums](#values-structs-and-enums)
- [Pattern matching, bindings, and control flow](#pattern-matching-bindings-and-control-flow)
- [Memory model: Perceus RC, `Arc<T>`, `Span<T>`, `Ptr<T>`, `Drop`, and `noa`](#memory-model-perceus-rc-arct-spant-ptrt-drop-and-noa)
- [Traits, generics, and `derive`](#traits-generics-and-derive)
- [Primitives, arrays, spans, and text](#primitives-arrays-spans-and-text)
- [Grammar and operator precedence](#grammar-and-operator-precedence)
- [Externs and host interop](#externs-and-host-interop)
- [Modules, exports, and imports](#modules-exports-and-imports)
- [Compiler passes and runtime](#compiler-passes-and-runtime)

## Values, structs, and enums

Volute is a pure functional, immutable, value-oriented language targeting 64-bit
native platforms (`x86_64` and `aarch64` on Linux, macOS, and Windows). Structs,
enums, and fixed arrays are value types laid out with natural C11 alignment. A
type that contains itself directly has infinite size and is rejected (use
`Arc<T>` for recursive types). Zero-sized types—`Unit`, empty structs without
`Drop`, or arrays of zero-sized elements—are erased from storage and ABI
signatures, though expressions that produce them still run.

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

## Pattern matching, bindings, and control flow

### `match` and `let ... in` patterns

`match` tests literals, enum cases (`List::Cons { head, tail }`), and struct
fields (`Point { x, y = 0 }`). Any field omitted from a pattern is ignored, so
`List::Cons` matches any `Cons`. Types named in patterns must be in scope.
Matches must be exhaustive, and any arm made unreachable by earlier arms is an
error.

`let <pattern> [: <type>] = <init> in <body>` binds an immutable value by
irrefutable pattern and infers its type unless annotated:

```volute
let Point { x, y } = p in
let count: USize = 0 in
x + y + Int32(count)
```

### Sequencing (`;`)

Binary `;` evaluates its left operand, discards its result (dropping any owned
resources eagerly), and evaluates to its right operand. Multi-step expressions
can nest `let ... in` and `;` directly inside method bodies, `if` branches,
`match` arms, or parentheses:

```volute
let big_value =
  let x = 42 in
  let y = 44 in
  x + y
in
big_value
```

Parameters and fields always state their types; a `def` without a return type
returns `Unit`. Receivers are always by-value `self`; there is no mutation and
no place assignment.

### `if`, tail recursion, and `Never`

`if cond then a else b` is an expression and always requires `else`.

Volute has no loop keywords (`while`/`loop`/`break`/`continue`); iteration is
written with tail recursion. All internal Volute functions use LLVM's `tailcc`
calling convention, and calls in tail position (including through `if`/`match`
branches and across mutually recursive functions of different arities) are
promoted to `tail call tailcc` for guaranteed O(1)-stack execution even at
`-O0`:

```volute
struct Sum
  def up_to(n: Int64, acc: Int64) noa -> Int64 =
    if n == 0 then acc else Sum::up_to(n - 1, acc + n)
```

`Never` is the uninhabited type (coercing to any expected type), returned by
`Panic::trap()` and any `-> Never` function.

## Memory model: Perceus RC, `Arc<T>`, `Span<T>`, `Ptr<T>`, `Drop`, and `noa`

### Built-in reference types

| Type | Layout | Construction / operations |
| --- | --- | --- |
| `Arc<T>` | 1-word (8-byte) stb-style pointer directly to `T` (`rc` at `ptr - 8`, alloc base at `ptr - max(8, align_of(T))`) | `Arc::new(v)` allocates; `a.get()` reads `T` (`noa`) |
| `Span<T>` | 3-word (24-byte) `{ data, len, box }` where `box` points to `ArrayBuf<T>` (`backing_len` at `box - 16`, `rc` at `box - 8`) or `null` for static literals | `arr.span()`, `Span::alloc<T>(len, fill)`, `s[i]`, `s.len()`, `s.subspan(start, len)`, `s.set(i, v)` (COW), `s.raw()` |
| `Ptr<T>` | 1-word (8-byte) opaque raw FFI pointer | Returned by `s.raw()`; passed directly to `extern def` (no dereference or pointer arithmetic in Volute) |

### Perceus ownership and `Drop`

The compiler inserts exact Perceus reference counting (`volute/perceus.py`) and
statically verifies balanced ownership on every control-flow path before code
generation:

- **Move-by-default**: a local's last use moves ownership without touching the
  reference count; earlier uses insert `Dup`.
- **Eager drops**: dead owned locals are dropped immediately on branch entry
  and before calls (not deferred to lexical scope exit). Backing `Span<T>`
  locals of `Ptr<T>` values from `Span::raw()` are kept alive across uses of
  the raw pointer.
- **Copy-on-write `Span::set`**: when `box != null` and `rc == 1`, `s.set(i, v)`
  drops the replaced element and updates `data[i]` in place in O(1); when shared
  or static, it allocates a fresh tightly sized buffer.
- **Constant-stack drops**: static `volute_drop_arc_<id>` helpers free the
  current box *before* tail-calling (`tail call tailcc`) the drop helper of a
  trailing `Arc<U>` field, so arbitrarily deep self- and mutually-recursive
  structures drop in O(1) stack space at `-O0`.
- **`Drop` trait**: implementing `trait Drop = def drop(self)` runs custom
  cleanup statically when the last reference to a value is dropped (and then
  drops any inner RC fields).
- **Leak detection**: the native runtime tracks all heap allocations and reports
  any leaks on exit (returning exit code 2 from standalone executables if any
  blocks remain live).

### Static no-allocation (`noa`)

Annotating a `def`, trait method, or `extern def` with `noa` asks the type
checker to verify statically that the function never heap-allocates or calls any
non-`noa` function. `Arc::new`, `arr.span()`, `Span::alloc`, and `Span::set`
may allocate and are rejected inside `noa`; `Arc::get`, `Span::len`,
`Span::subspan`, `Span::index`, and `Span::raw` are `noa`.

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
expression—literals, `let` bindings, `if`/`match`, integer/`Bool` operators and
conversions, and calls to `noa` functions over integers, `Bool`, and `Unit`.
Compile-time evaluation is order-independent across declarations, checks integer
arithmetic and conversions for overflow, and rejects cyclic calls. Open
arithmetic on value parameters (such as `[n + 1]Int32`), aggregates, floats,
strings, non-`noa` functions, and intrinsics are not supported in compile-time
expressions.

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
| Unsigned integers | `UInt8`, `UInt16`, `UInt32`, `UInt64`, `USize` (64-bit) |
| Floating-point | `Float32`, `Float64` |
| Other | `Bool`, `Unit`, `Never` |

Literals default to `Int32` and `Float64` unless standing where an expected
type is known—an annotated `let`, return expression, argument, field, the other
operand of a binary operator, or inside value-preserving unary/binary
expressions (`let x: Float32 = 1.0 / 3.0 in ...` infers `Float32` for both
literals). A leading sign is part of the literal, so `-128` fits `Int8`.

Integer `+`, `-`, and `*` wrap modulo bit width. `/` and `%` round toward zero
and trap on a zero divisor or `MIN / -1`. Shift counts (`<<`, `>>`) are taken
modulo the type's width. Unary `-` applies to signed integers and floats; `~` to
integers; `!` to `Bool`. Apply a primitive type name to convert explicitly
(`Int64(n)`): float-to-int truncates toward zero and saturates; narrowing
integers drop high bits.

### Arrays and spans

`[N]T` is a fixed-length array whose count `N` (a `USize` value parameter or
compile-time expression) is part of the type. `Span<T>` is a bounds-checked
3-word slice over an array buffer (`arr.span()` copies the array into an
`ArrayBuf<T>`, `Span::alloc<T>(count, fill)` allocates a runtime-sized buffer
initialized from `fill`, `s.subspan(start, count)` creates an O(1) zero-copy
sub-slice trapping on overflow or out-of-bounds, `s.set(index, value)` returns
an updated span with O(1) in-place update when uniquely owned and COW when
shared, and `.len()` returns its `USize` length). Spans compare by element with
`==`; compare arrays via `a.span() == b.span()`.

### Text and formatting

`Text` (defined in `volute/lib/prelude/text.volute`) is an immutable UTF-8
wrapper over `Span<UInt8>`. String literals live in static data with zero heap
allocation (`box = null`). `.len()` and `.byte(i)` inspect bytes without
copying, and `.concat(other)` joins two texts. Valid escapes are `\n`, `\r`,
`\t`, `\0`, `\\`, `\"`, and `\u{1F41A}` for Unicode scalar values.

`fmt("first {}, total {}\n", first, total)` requires a string literal format
(`{{` and `}}` escape braces), checks argument count at compile time, formats
values via `Display::display(self) -> Text` (implemented by numbers via C11
`snprintf`, `Bool`, `Text`, and `Arc<T: Display>`), and builds the result.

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
| 2 | `-`, `!`, `~` | Unary prefix |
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
| 13 (loosest) | `;` | Sequencing (right-associative with `let ... in`) |

A `match` arm body accepts `let ... in`, `if ... then ... else`, and
expressions up to bitwise XOR (`^`) directly; wrap forms containing bare `|`
(bitwise OR or nested `match`) or `;` sequences in parentheses.

## Externs and host interop

Use prefix `cfg(...)` attributes before a top-level `struct`, `enum`, `trait`,
`impl`, or `import` group to select definitions for a build. `os` (`linux`,
`macos`, or `windows`) and `arch` (`x86_64` or `aarch64`) are derived from
`--target <triple>` (defaulting to the host machine's 64-bit triple).
Comma-separated predicates (and multiple stacked `cfg(...)` attributes) must all
match. To gate individual methods on a type, place them in a `cfg(...) impl`
block:

```volute
struct Clock

cfg(os = linux)
impl Clock =
  extern def now() noa -> Float64 from "linux_now"

cfg(os = macos)
impl Clock =
  extern def now() noa -> Float64 from "macos_now"
```

Place `cfg(...)` directly before each top-level declaration (and before
`derive(...)` on a `struct` or `enum`). A guard on a `struct` or `enum` also
covers its inline methods and derived impls. The parser parses every alternative
into the AST, and elaboration validates every `cfg(...)` predicate before
filtering and dropping modules unreachable through active imports.

Runtime-provided functions are declared as `extern def` inside a `struct` or
non-generic `impl` and can satisfy trait requirements:

```volute
struct Print
  extern def print(text: Text) noa from "volute_runtime__print_utf8"
```

Extern methods cannot have type parameters, and the compiler trusts their
declared signatures. Aggregate parameters are passed to C as `const` pointers
(`const VoluteSpan *` for `Span<T>`/`Text`); `Ptr<T>` passes as `void *`;
`VoluteHostRef` returns are bridged via thin generated C wrappers in
`<entry>_ffi.c`.

Compiler-supplied intrinsics use the parallel `intrinsic def` form (allowed
only in the standard library namespaces `prelude` and `std`), which may take
type parameters and binds to built-in compiler lowering rather than a host import.

Opaque host handles—represented in the C ABI as `VoluteHostRef` (`{ void *value; void (*release)(void *); }`) with stb-style Perceus lifetime tracking—are
declared as `struct extern GpuBuffer`. They have no fields or type parameters,
cannot be constructed directly in Volute, and pass their `void *` handle
directly across `extern def` calls (`Option<GpuBuffer>` bridges symmetrically to
nullable `void *` in parameters and nullable `VoluteHostRef` in return types).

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
  exports `Option`, `Panic`, `Drop`, `Text`, `Display`, `Index`, `PartialEq`,
  `Eq`, `PartialOrd`, `Ord`, and the operator traits (`Add`, `Sub`, `Mul`,
  `Div`, `Rem`, `Neg`, `Not`, `BitNot`, `BitAnd`, `BitOr`, `BitXor`, `Shl`,
  `Shr`).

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
  Tree-sitter parse trees and desugars surface syntax (`if`, `and`, `or`, `;`,
  operators, `fmt`, `include_str`, inline `def`s, `derive`) into the minimal
  core `ast.Program` (`volute/ast.py`).
- `volute/formatter.py` — formats `.volute` source directly from Tree-sitter
  CSTs, preserving comments and magic trailing commas without polluting `ast.py`.
- `volute/tir.py` — elaborates `ast.Program -> tir.Program`, synthesizing
  primitive operator impls and resolving modules, bounds, impls, `Drop` impls,
  `noa` constraints, and pattern decision trees once.
- `volute/mir.py` — monomorphizes `tir.Program`, computes natural C11-aligned
  layouts, structural `RcPlan`s, and resolved extern ABIs, and lowers function
  bodies to raw value-level ANF MIR (`mir.Program`, no RC ops).
- `volute/perceus.py` — runs 2-fact backward liveness (`last` / `dead`), inserts
  exact Perceus `Move`/`Dup`/`Drop` (keeping `Span<T>` alive across `Span::raw`
  uses), promotes tail calls to `TailCall`, annotates per-call `live_rc` sets,
  and statically verifies balanced ownership on every path (`perceus.verify`).
- `volute/llvm.py` — emits LLVM 18+ opaque-pointer IR (`<entry>.ll`) via
  `llvmlite.ir` using `tailcc` for internal functions and `ccc` for exports and
  externs, plus thin C FFI wrappers (`<entry>_ffi.c`) and a C ABI header
  (`<entry>.h`).
- `volute/dist.py` — writes `.ll`, `_ffi.c`, `.h`, and `build.ninja`, invokes
  bundled PyPI `ninja` with `clang --target=<triple>` (and `-flto` at `-O1`+),
  and drives `volute build` / `volute run`.

### C runtime

A single native C11 runtime lives under `volute/runtime/` (`volute_runtime.h`
and `volute_runtime.c`), providing tracked aligned heap allocation
(`volute_alloc`, `volute_free`, `volute_report_leaks`), `VoluteHostRef` release,
`snprintf`-backed number formatting, UTF-8 text concatenation and stdout output,
and the standalone `main()` entry point.
