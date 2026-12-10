# Volute Language Design Review

A review of Volute's design and implementation as it stands today, evaluated against its stated goals:

- **Goal:** A simple, statically-typed Python killer built on the Wasm stack.
- **Intended projects:** Graphics and rendering research, ML / tensor math (SL and RL, for rendering a la DLSS and robotics/games), games, and day-to-day data processing utilities.
- **Plan:** Keep the language small and lean; write most code in Volute with a thin runtime exposing WebGPU and platform APIs; single monorepo (no package manager yet).
- **Planned concurrency:** Coroutines for cooperative multitasking (games) and channels for fiber/thread IPC.

---

## 1. What Is Working Well (Protect These)

- **Lean, disciplined compiler architecture:** ~4.5k lines end-to-end across `grammar.js`, `parser.py`, `ast.py`, `tir.py`, and `wasm.py`, with a conflict-free LR(1) grammar, Maranget pattern compilation, and zero external assembler dependency.
- **No `null` in the language:** Algebraic `enum`s, exhaustive `match`, and `Never` give safe `Option`/`Result` semantics without null-pointer bugs.
- **Definition-site type-checked, monomorphized generics:** Clear errors where generic code is written, zero-size type erasure, and static dispatch.
- **Compile-time `fmt(...)` and `derive`:** High daily-driver value per line of compiler code.

---

## 2. Tier 1 — Architectural Blockers for Intended Domains

### A. No Runtime-Sized Arrays, and the WasmGC vs. Linear Memory Split

Today Volute only has compile-time fixed `[N]T` (constructible only from array literals) and `[]T` spans over them. There is no way to allocate an array of runtime length `n`, which blocks building `Vec<T>`, `HashMap<K, V>`, meshes, or tensors.

More fundamentally for WebGPU, ML tensors, and Workers:

- **WasmGC arrays are opaque to JS and WebGPU.** In `src/volute/volute_runtime_common.mjs` (lines 60–73), crossing the boundary copies one byte per exported call. Uploading multi-megabyte vertex buffers, textures, or tensors to `GPUQueue.writeBuffer` or transferring them to a Web Worker cannot work through per-element GC accessors.
- **WasmGC arrays cannot use Wasm SIMD (`v128.load`/`v128.store`)**, which only operate on linear memory.

Either Volute needs a hybrid model (WasmGC for objects + linear-memory buffers for bulk numeric/GPU/IO data), or a unified linear-memory model.

### B. All Structs Are Mutable Heap References

Every struct and record is currently a heap-allocated WasmGC object with all fields mutable (`src/volute/wasm.py`, lines 292–294 and 1466).

For graphics, ML, and games, this causes three major issues:

1. **Allocation churn and pointer chasing:** `Vec3`, `Mat4`, `Quat`, `Ray`, and `Color` allocate on every operation, and `[]Vec3` becomes an array of pointers to individually boxed `Vec3`s—poor cache locality and incompatible with flat GPU buffer layouts.
2. **Accidental aliasing:** `var prev = body.pos; body.pos.x <- body.pos.x + dx;` silently mutates `prev`. Without value semantics or field immutability, math types are an aliasing footgun.
3. **Mutable `Text`:** `text.utf8()` exposes the underlying mutable `[]UInt8` span without copying. This breaks UTF-8 invariants, makes `Text` unsafe as a map key, and forces every string literal evaluation to allocate and copy a fresh array (`src/volute/wasm.py`, lines 724–734).

### C. Thin Host Runtime Interop (WebGPU and Browser Async)

- **No opaque host handle type (`externref`):** `extern def` currently only passes Volute types (`src/volute/tir.py`, line 909). Without opaque `externref` handles (e.g., `extern struct GpuDevice`), the runtime must maintain manual JS integer handle tables (`i32 -> GPUObject`) and manual lifetime management.
- **Single hardcoded import namespace:** All externs import from `"volute_runtime"` (`src/volute/wasm.py`, line 436).
- **Synchronous `main()`-only entry point:** `src/volute/dist.py` (lines 133–140) only calls `instance.exports.main()`. WebGPU (`requestDevice`, `mapAsync`) is asynchronous, and browser games are driven by `requestAnimationFrame` and DOM events, requiring host-callable exports or a scheduler entry point.

### D. Coroutines and Channels Architecture

1. **Fiber channels vs. thread IPC channels differ fundamentally on Wasm:**
   - **Intra-thread fiber channels** can pass any value in-Wasm with zero host overhead and deterministic tick ordering (though mutable reference aliasing across yields needs care).
   - **Thread-to-thread IPC (Web Workers / Node Worker Threads)** cannot pass WasmGC objects across instances—only serializable values or transferable/shared linear-memory buffers. The type system should distinguish them (e.g., a `Send`/wire bound or separate channel types).
2. **Implementation tradeoffs:**
   - **Stackless compiler transform** (state-machine struct): portable across all Wasm engines today, tiny per-fiber memory footprint (good for thousands of game entities), at the cost of colored coroutine functions.
   - **Wasm Stack Switching (`cont.new`/`suspend`/`resume`)**: colorless stackful coroutines, but gated on runtime/tooling adoption of the proposal.
   - **Host async bridge:** Driving a deterministic in-Wasm cooperative scheduler per `requestAnimationFrame` tick, with JS async callbacks (WebGPU `mapAsync`, `fetch`, Worker messages) pushing completions into Volute channels, keeps JS Promises out of Volute code.
3. **Companion features needed for real game/IO coroutines:**
   - **`select`** to wait on the first ready channel, timer, or cancellation signal.
   - **Cancellation and deterministic cleanup (`defer` / destructors)** for GPU handles and channel waiters when a fiber is killed.
   - **Tail calls (`return_call` / `return_call_ref`)** for stack-safe state machines and actor loops (`README.md`, line 207 currently notes every call grows the stack).

---

## 3. Tier 2 — "Python Killer" and Math/ML Ergonomics

1. **No operator overloading (beyond `==`/`!=`) and no generic traits / associated types** (`src/volute/tir.py` lines 1777–1805; `tree-sitter-volute/grammar.js` lines 118–123):
   - Graphics (`p + d * t`, `m * v`, `-n`) and ML (`(y_hat - y) * scale`, `t[i]`) need trait-based `Add`/`Sub`/`Mul`/`Div`/`Neg`/`Ord`/`Index`.
   - Supporting `Mat4 * Vec4 -> Vec4`, `Vec3 * Float32 -> Vec3`, `Index<I>`, and `Iterator` requires generic traits and/or associated types (`type Output`, `type Item`).
2. **Java-style namespace boilerplate:**
   - Files can only declare `struct`, `enum`, `trait`, and `impl` (`tree-sitter-volute/grammar.js`, lines 45–49), forcing dummy wrapper structs like `ArrayMath` and `Print` (`examples/arrays_records.volute`, lines 3–29).
   - Module-level `def` and `const` (plus qualified access) would eliminate this boilerplate.
3. **Control-flow friction:**
   - **No early `return`** (causes rightward drift in guard clauses and `Option`/`Result` handling).
   - **No one-armed `if`** (`if_expr` requires `else`, `tree-sitter-volute/grammar.js`, lines 297–304).
   - **No `for` loops** and **no compound assignment (`+=`, `-=`, `*=`)**.
   - **`while` body requires `_closed_expr`** (`tree-sitter-volute/grammar.js`, lines 216–221), forcing parentheses even around a single assignment.
4. **The bitwise `|` precedence trap** (`tree-sitter-volute/grammar.js`, lines 248–255):
   - Because `|` separates `match` arms, bitwise `|` binds looser than `and`, `or`, `==`, and `<`. Thus `a | b == c` parses as `a | (b == c)`. Changing match arm syntax (e.g., `case` or braces) would allow `|` to sit alongside `&` and `^`.
5. **`Float32` literal friction:**
   - `expr()` drops `expected` on `BinaryExpr` (`src/volute/tir.py`, lines 1615–1616), so `var y: Float32 = 1.0 / 3.0` and `Vec3 { x = 1.0 + 2.0, ... }` fail without explicit `Float32(...)` casts.
   - `int_literal` (`tree-sitter-volute/grammar.js`, line 563) only supports decimal—hex (`0xFF00AA`), binary (`0b1010`), and digit separators (`1_000_000`) are missing.
6. **No dynamic dispatch (`dyn Trait`):**
   - Needed for heterogeneous game entities, UI widgets, render materials/passes, and ML layer lists. WasmGC closures (`src/volute/wasm.py`, lines 302–309) already use the exact open-struct + `call_ref` pattern that makes `dyn Trait` cheap.
7. **Monorepo module scaling:**
   - Imports are rooted at `entry.parent` (`src/volute/parser.py`, lines 52 and 71–73), which breaks when multiple apps under `apps/*` share libraries under `libs/*`.
   - Flat imports without aliases (`as`) or qualified names (`gpu.Buffer` vs. `io.Buffer`) will collide as the monorepo grows.
   - All fields of an exported struct are public and mutable, leaving no encapsulation for invariants (`Vec`, `Tensor`, `Channel`).

---

## 4. Tier 3 — Concrete Bugs and Backend Quick Wins

1. **`SPECIALIZATION_LIMIT = 512` caps total program size** (`src/volute/wasm.py`, lines 149–155 and 1302):
   `len(self.started) == 512` counts every compiled function in the entire program rather than instantiation depth per generic method.
2. **`==` / `!=` lookup does not restrict to `PartialEq`** (`src/volute/tir.py`, lines 1822–1824):
   Unlike `fmt()` (which passes `only=display_trait`, lines 1862–1864), `equality()` passes `only=None`. An inherent `def eq(...)` method on a struct shadows `PartialEq.eq`.
3. **Partial overlap hole in generic impl coherence** (`src/volute/tir.py`, lines 1064–1068; `src/volute/wasm.py`, lines 215–226):
   `_register_impl` checks one-way subsumption only, not full unification. Two partially overlapping impls (e.g., `Pair<T, Int32>` and `Pair<Int32, U>`) both register, and `wasm.py`'s `resolve_trait_impl` silently picks whichever appears first in `program.impls`.
4. **Packed array storage only packs `UInt8`** (`src/volute/wasm.py`, lines 314–322):
   `Int8`, `Int16`, `UInt16`, and `Bool` arrays store 32-bit `i32` elements (2x–4x bloat for quantized weights, 16-bit mesh indices, and masks).
5. **Nullable WasmGC refs everywhere** (`src/volute/wasm.py`, lines 1488–1489):
   `Ref` emits `0x63` (`ref null $T`) even though Volute has no `null`; using non-nullable `0x64` on parameters, returns, and fields removes unnecessary null checks.
6. **Payload-less enums and math intrinsics:**
   - Payload-less enums currently allocate heap structs instead of lowering to `i32`, and nullary cases like `Option.None` allocate on every construction.
   - Single-instruction Wasm math/bit ops (`sqrt`, `abs`, `min`, `max`, `floor`, `ceil`, `trunc`, `copysign`, `clz`, `ctz`, `popcnt`) are not yet exposed.
7. **Doc/implementation mismatch on closure captures:**
   `README.md` states a closure cannot set what it captured, while `src/volute/tir.py` (lines 1742–1764) only forbids reassigning captured locals—mutating fields of a captured struct (`p.x <- ...`) is permitted.
