# `volute`

A small, pure functional, value-oriented programming language with Perceus
reference counting, `Drop`, guaranteed `tailcc` tail-call optimization, and an
LLVM IR backend (`llvmlite` + `clang` + `ninja`) targeting 64-bit native
executables (`x86_64` / `aarch64` on Linux, macOS, and Windows).

```volute
struct Vec2 { x: Float32, y: Float32 }
  def scale(self, k: Float32) noa -> Vec2 =
    Vec2 { x = self.x * k, y = self.y * k }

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
  | Cons { head: T, tail: Arc<List<T>> }

struct Demo
  def total<T: Area>(items: Arc<List<T>>, acc: Float32) noa -> Float32 =
    match items.get() with
      | List::Nil -> acc
      | List::Cons { head, tail } -> Demo::total(tail, acc + head.area())

  def main() =
    let size = Vec2 { x = 3.0, y = 4.0 }.scale(2.0) in
    let rest = Arc::new(List::Cons { head = Shape::Rect { size = size }, tail = Arc::new(List::Nil) }) in
    let shapes = Arc::new(List::Cons { head = Shape::Circle { radius = 2.0 }, tail = rest }) in
    Print::print(fmt("size={} total={}\n", size, Demo::total(shapes, 0.0)))

struct Print
  extern def print(text: Text) noa from "volute_runtime__print_utf8"
```

- **Pure immutable values & Perceus RC**: `struct`, `enum`, and `[N]T` arrays
  use natural C11 alignment. `Arc<T>` is a single-word stb-style reference-counted
  pointer (`rc` at `ptr - 8`); `Span<T>` is a 3-word `{ data, len, box }`
  bounds-checked slice with O(1) zero-copy `subspan` and Perceus copy-on-write
  `set`; `Ptr<T>` is an opaque raw FFI pointer. `trait Drop` runs cleanup
  statically when the last reference dies, with O(1)-stack drops on recursive
  types.
- **Static guarantees**: `noa` statically verifies a function never
  heap-allocates; traits and bounded generics check once at declaration and
  monomorphize; `match` is exhaustive; `perceus.verify` statically checks
  ownership balance on every path; the grammar is conflict-free LR(1).
- **LLVM (`llvmlite`) backend & guaranteed TCO**: emits LLVM 18+ IR with
  `tailcc` (`tail call tailcc` gives arbitrary-signature O(1)-stack tail calls
  even at `-O0`), thin C FFI wrappers, a C ABI header, and a single native C11
  runtime (`volute_runtime.c`) compiled and linked with `clang` and bundled
  `ninja`.

See [doc/language.md](doc/language.md) for the full language, compiler, and
runtime reference, and [examples/](examples/) for runnable programs.

## Build and run

Requires `clang` (`ninja` is bundled via PyPI in the project venv; `shell.nix`
provides the full toolchain). Pass a source file containing a `Main` struct
with a zero-argument static `main` method (or pass `--entry <Struct>` to
override):

```sh
uv run volute build examples/hello_world.volute
uv run volute run examples/hello_world.volute
uv run volute build examples/hello_world.volute -O2
uv run volute build examples/hello_world.volute --target aarch64-unknown-linux-gnu
```

Outputs are written under `build/volute/` (`.ast`, `.ll`, `_ffi.c`, `.h`,
`build.ninja`, and the linked native executable). Pass `--target <triple>`
for 64-bit `{linux, macos, windows}` × `{x86_64, aarch64}`, and `-O0`..`-O3`,
`-Os`, or `-Oz` to set the optimization level (enabling `-flto` at `-O1`+).

## Development

Targets Python 3.14 and C11 (`shell.nix` provides the full toolchain):

- `make` — generate the Tree-sitter parser, sync `.venv`, and run `ruff`,
  strict `basedpyright` (no explicit or inferred `Any`), and `volute format --check`.
- `make test` — run the test suite (`uv run --locked pytest tests/`).
- `make format` — format Python and Volute files.
