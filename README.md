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

Bazel (Bzlmod) rules in [bazel/defs.bzl](bazel/defs.bzl) (`volute_library`,
`volute_binary`, `volute_browser_binary`) orchestrate native C11 builds,
hermetic Emscripten browser builds via BCR `emsdk`, and `cfg`-gated C link
dependencies (`@platforms//os:emscripten`):

```sh
bazelisk run //examples:hello_world
bazelisk build //examples:hello_world_browser
bazelisk test //tests/bazel/...
```

Run `make sync` once first to build the local Tree-sitter grammar into `.venv`
(or set `VOLUTE_PYTHON` to an environment with `tree-sitter-volute` installed).
Direct CLI invocation (`volute build <file> <Entry>`) remains available for
standalone builds and emits `.ast`, `.c`, `.h`, and linked artifacts under
`build/volute/`.

## Development

Targets Python 3.14 and C11 (`shell.nix` provides the full toolchain):

- `make` — generate the Tree-sitter parser, sync `.venv`, and run `ruff` +
  strict `basedpyright` (no explicit or inferred `Any`).
- `make test` — run the test suite (`uv run --locked pytest tests/`).
- `make format` — format Python and Volute files.
