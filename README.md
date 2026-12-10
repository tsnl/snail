# `volute`

A small, value-oriented programming language that compiles directly to Wasm32
or Wasm64 for NodeJS and browsers, or through C11 for native Clang and Emscripten.

```volute
struct Vec2 { x: Float32, y: Float32 }
  def scale(*self, k: Float32) noa =
    self.x <- self.x * k;
    self.y <- self.y * k

impl Vec2: Display =
  def display(self) -> Text = fmt("({}, {})", self.x, self.y)

trait Area =
  def area(self) noa -> Float32

enum Shape
  | Circle { radius: Float32 }
  | Rect { size: Vec2 }

impl Shape: Area =
  def area(self) noa -> Float32 =
    match self with
      | Shape::Circle { radius } -> 3.14159 * radius * radius
      | Shape::Rect { size } -> size.x * size.y

enum List<T>
  | Nil
  | Cons { head: T, tail: &List<T> }

struct Demo
  def total<T: Area>(items: List<T>, acc: Float32) noa -> Float32 =
    match items with
      | List::Nil -> acc
      | List::Cons { head, tail } -> Demo::total(*tail, acc + head.area())

  def main() =
    var size = Vec2 { x = 3.0, y = 4.0 };
    size.scale(2.0);
    var rest = List::Cons { head = Shape::Rect { size = size }, tail = &List::Nil };
    var shapes = List::Cons { head = Shape::Circle { radius = 2.0 }, tail = &rest };
    Print::print(fmt("size={} total={}\n", size, Demo::total(shapes, 0.0)))

struct Print
  extern def print(text: Text) noa from "volute_runtime__print_utf8"
```

- **Value types & explicit indirection**: `struct`, `enum`, and fixed arrays
  pack densely in linear memory. `*self` mutates a place with `<-` without heap
  promotion; `&T` and `^T` provide reference-counted strong/weak pointers
  (including interior pointers) with a self-hosted allocator and leak reporting.
- **Static guarantees**: `noa` statically verifies a function never
  heap-allocates; traits and bounded generics check once at declaration and
  monomorphize; `match` is exhaustive; the grammar is conflict-free LR(1).
- **Direct Wasm32/Wasm64 & host bridge**: emits `.wasm` directly (no external
  assembler) with a TypeScript runtime for Node 26+ (Dawn WebGPU, SEA binaries)
  and browsers (WebGPU, DOM, JSPI).

See [doc/language.md](doc/language.md) for the full language, compiler, and
runtime reference, and [examples/](examples/) for runnable programs.

## Build and run

The direct Wasm runtime uses Node 26+ for JSPI and WebGPU. Pass a source file and the struct
holding a zero-argument static `main` method:

```sh
uv run volute build examples/hello_world.volute HelloWorld
uv run volute run examples/hello_world.volute HelloWorld
uv run volute run examples/hello_world.volute HelloWorld --arch wasm64
uv run volute build examples/hello_world.volute HelloWorld --target browser
```

Outputs are written under `build/volute/` (`.ast`, `.wasm`, compiled runtime,
and entry point; NodeJS bundles include `npm run sea` for standalone binaries).
Pass `--arch wasm32` (default) or `--arch wasm64` to select 32-bit or 64-bit
linear memory, and `-O1`..`-O4`, `-Os`, or `-Oz` to optimize with Binaryen's
`wasm-opt`.

### C backend

The C backend uses Clang on native x86-64 and AArch64 and Emscripten for the
browser. The development shell includes both toolchains.

```sh
uv run volute run examples/hello_world.volute HelloWorld --target native
uv run volute run examples/hello_world.volute HelloWorld --backend c --target browser
uv run volute build examples/hello_world.volute HelloWorld --backend c --library
```

Each C build writes the generated `.c` and public `.h` beside its output.
`--library` produces a static archive. For an executable, pass a C host adapter
with `--link adapter.c`. Its declarations are in the generated header.
The bundled C host handles synchronous calls and UTF-8 output. The direct
Wasm runtime supplies JSPI and the existing WebGPU bindings.

## Development

Targets Python 3.14 and Node 26 (`shell.nix` provides the full toolchain):

- `make` — generate the Tree-sitter parser, compile `runtime/`, sync `.venv`,
  and run `ruff` + strict `basedpyright` (no explicit or inferred `Any`).
- `make test` — run the test suite (`uv run --locked pytest tests/`).
- `make format` — format Python files with Ruff.
