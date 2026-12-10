# Colorless suspension on the C target

A Volute method may call a host operation that finishes on another turn of
the event loop. Its callers use ordinary calls, including through generic
methods and trait implementations. The C backend learns which concrete
methods may suspend from the call graph after specialization. A method
outside that set keeps its synchronous C calling convention.

## A continuation owns an invocation

Consider `main → draw → read_pixel → map_buffer`. Each potentially suspending
invocation has a stable frame containing its return address, a program counter,
the local values needed after suspension, and storage for addressed places.
The task owns its frames, and the scheduler drives its top frame. A call within
the resumable set pushes a child, moves its arguments and returns to the
scheduler. A normal return transfers the result to its destination, pops the
child and sets the caller's next PC. Recursive calls use the same trampoline.

Addressed locals live in their final location from entry. In particular, a
raw `*self` may point into a caller's frame while a child waits. Popping the
child first preserves this borrow. The initial layout gives every MIR local its own frame field. A later liveness pass can remove or reuse fields whose
values and addresses die before the next suspension.

The host reserves a fixed-capacity task stack up front.
The runtime aligns the first frame inside it, accounting for the leading
padding. Frames grow toward the end of it. Stack exhaustion has its own task status.
This keeps suspension compatible with `noa`, including when it borrows an
addressed local. The existing checker continues to enforce Volute heap
allocation rules and transitive calls to `noa` methods. Scheduler tickets
also come from a pool reserved by the host. A future segmented stack can
reuse nonmoving chunks or use the same bounded mode.

## Suspension and ownership in MIR

The compiler classifies concrete functions by following calls backwards from
callback-backed externs. Branches, loop edges and recursive cycles participate.
A resumable call has three ownership states.

1. Before a child is installed the caller still owns argument temporaries.
   Stack or ticket exhaustion unwinds this state.
2. While the child runs, it owns moved arguments. An extern instead borrows
   its arguments and the caller keeps their owners. The result is uninitialized.
3. Successful return or host delivery installs the result and advances the
   caller's PC in one scheduler turn. Abandoning at this PC drops the result.

The MIR ARC plan for each parked PC identifies the initialized owners.
An unwind runs those drops once from the innermost frame outward. Normal
execution follows the existing MIR moves, retains, drops and return.
A compiler trap such as an out-of-bounds access retains its existing
process-level behavior. A failed callback is a task-level failure.

## The C boundary

`volute/rt/task.h` defines the scheduler and adapter ABI. The host owns the
scheduler, the ticket pool, each task and its stack. It must keep the scheduler
and tickets alive until every accepted registration and wake callback has
returned and every completion has been drained. A task and its stack can be released once the
task reaches a terminal status, including cancellation.

- `volute_task_start` installs and queues a root. The host initializes the
  root's arguments before the next tick. The frame header must be the first
  member of each generated frame. `volute_push` installs a child and records
  its caller's successful return PC. `volute_return` transfers control.
- `volute_wait` reserves a single-shot ticket and records the destination and
  successful resume PC. The adapter receives this ticket and any borrowed
  arguments. It copies or retains everything the host API will access after
  registration. Task cancellation can release the original argument storage.
- A C callback calls `volute_complete(userdata, ok, value, accept, dispose)`
  exactly once. `value` is a word or a pointer to an owned payload. The callback
  can run during registration, later on the same thread, or on a foreign
  thread. It publishes to the scheduler's completion queue with C11 atomics.
  All tasks in a linked program share an owner thread for frames, task
  status and Volute ARC.
- On success the scheduler calls `accept(destination, value)` to move the
  payload into the result. Unit can omit the function. Failure or cancellation
  calls `dispose(value)` when supplied. These functions own cleanup of their
  respective payloads. An adapter that rejects registration synchronously
  publishes one failure itself. It must know the provider will make no
  subsequent callback. A provider that never fires must quiesce/unregister
  before its adapter supplies the outstanding completion.
- Start, cancel and tick run on the owner thread. Cancel between ticks.
  A tick drains a snapshot of completions in atomic publication order, then
  executes at most one ready frame step in FIFO order. A nested tick returns
  immediately.
- A host can supply a thread-safe wake function and userdata at scheduler
  initialization. Each completion publishes first, then signals the host.
  A browser wake posts a future turn (for example a timer); an existing
  animation loop can instead keep ticking. A turn drains a bounded number
  of ticks and schedules a follow-up if its budget runs out. A native wake
  can post a semaphore. The owner drains available work, then waits on that
  semaphore; an early signal leaves a permit for the next wait. Native
  callbacks requiring explicit WebGPU event processing also need the
  provider's event pump. Wake functions run on the publishing thread and
  must defer scheduler entry.

For example, a WebGPU buffer map adapter places the ticket in `userdata1`
and passes an ordinary C function in `WGPUBufferMapCallbackInfo.callback`.
That function can publish the map status immediately. If it forwards the
diagnostic message it must copy the string before returning. Native hosts
using process-events callbacks pump the WebGPU instance; browser hosts yield
while the browser delivers completions. The generated resume code and C
scheduler are shared across both environments.
[WebGPU asynchronous operations](https://webgpu-native.github.io/webgpu-headers/Asynchronous-Operations.html)


## Writing an adapter

A callback-backed declaration has the form
`extern def read_pixel() -> UInt32 from "callback:read_pixel"`. The generated
program header declares `void read_pixel(VoluteTicket *ticket)`. Other input
parameters follow the usual C host ABI, including borrowed handles. The
adapter calls the registration function and returns immediately. A suitable
C callback for a word-sized result is:

```c
static void store_pixel(void *destination, uintptr_t value) {
    *(uint32_t *)destination = (uint32_t)value;
}

static void pixel_ready(VoluteTicket *ticket, bool ok, uint32_t value) {
    volute_complete(ticket, ok, value, store_pixel, NULL);
}
```

A scalar result uses its MIR register width. Aggregates use the target's
Volute memory layout. An adapter may place a wider value or an owned message
in a separately allocated payload and publish its address. It releases that
payload in both its accept and dispose functions. For a callback-backed
extern returning an opaque host handle, the generated header supplies
`<link-name>_store(destination, VoluteHostRef)`. Call it in the scheduler's
accept function to transfer the reference into the program. Dispose releases
an undelivered handle directly.

For library builds a resumable export provides `<name>_start(task, scheduler,
stack, capacity, result, ...args)`. A Volute entry is named `volute_main_start`.
The caller can supply result storage or pass `NULL` to discard the result.
An aggregate export supplies the aligned `<name>_result` storage type. When
the result contains ARC owners the header also declares
`<name>_drop_result`, which releases a successfully transferred result.
The root takes ownership of arguments after its frame fits in the task stack.
Starting two invocations with independent stacks schedules two cooperative
tasks. If the first waits, the second can run. Task creation and cancellation
are host operations in this version. Volute code uses ordinary functions and
method calls.

The executable driver reserves a 1 MiB stack and one ticket for its single
entry task. Native wakeups use a condition variable and a remembered signal.
Emscripten schedules bounded turns at 60 Hz. A library host chooses its own
capacity, pool size and event integration. Each Volute step runs cooperatively
until a potentially suspending call or a return. Long-running synchronous
code must finish before another ready task can run.

The browser example copies a GPU buffer, awaits a real map operation in its
Emscripten host adapter, and prints the value 42 from the resumed program.
From the repository root, run:

```sh
volute run examples/async-readback/main.volute Main --backend c --target browser \
  --link examples/async-readback/browser.c
```
