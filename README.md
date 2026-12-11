# `volute`

A small, value-oriented programming language that compiles to portable C11 for
native executables (`clang`/`gcc`) and browsers (`emcc`/Emscripten).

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
- **C11 backend & dual C runtimes**: emits standalone C11 and a C ABI header,
  linking against a native C runtime (stdout) or an Emscripten browser C
  runtime (`EM_JS` / `Module.voluteWrite`).

See [doc/language.md](doc/language.md) for the full language, compiler, and
runtime reference, and [examples/](examples/) for runnable programs.

## Build and run

Requires a C11 compiler (`clang` or `gcc`) for native targets, or Emscripten
(`emcc`) for browser targets. Pass a source file and the struct holding a
zero-argument static `main` method:

```sh
uv run volute build examples/hello_world.volute HelloWorld
uv run volute run examples/hello_world.volute HelloWorld
uv run volute build examples/hello_world.volute HelloWorld --emit-c
uv run volute build examples/hello_world.volute HelloWorld --target browser
```

Outputs are written under `build/volute/` (`.ast`, `.c`, `.h`, and the linked
native executable or browser `.js`/`.wasm`/`.html` bundle). Pass `--target
native` (default) or `--target browser`, `--arch x86_64|aarch64|wasm32|wasm64`,
`--emit-c` to stop after emitting `.c`/`.h`, and `-O0`..`-O3`, `-Os`, or `-Oz`
to set the C compiler optimization level.

### Building with Bazel

Bazel (Bzlmod) rules in [bazel/defs.bzl](bazel/defs.bzl) (`volute_library`,
`volute_binary`, `volute_browser_binary`) orchestrate native C11 builds,
hermetic Emscripten browser builds via BCR `emsdk`, and `cfg`-gated C link
dependencies (`@platforms//os:emscripten`):

```sh
bazel run //examples:hello_world
bazel build //examples:hello_world_browser
bazel test //tests/bazel/...
```

## Development

Targets Python 3.14 and C11 (`shell.nix` provides the full toolchain):

- `make` — generate the Tree-sitter parser, sync `.venv`, and run `ruff` +
  strict `basedpyright` (no explicit or inferred `Any`).
- `make test` — run the test suite (`uv run --locked pytest tests/`).
- `make format` — format Python and Volute files.
