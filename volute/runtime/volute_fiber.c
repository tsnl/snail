#define _DEFAULT_SOURCE

#include "volute_fiber.h"
#include "volute_runtime.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unwind.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

/*
 * Guard-paged virtual stack pool (`VoluteStackPool`)
 */

enum {
    VOLUTE_MIN_STACK_SIZE = 65536,
    VOLUTE_STACK_POOL_CAP = 16,
};

typedef struct VoluteStack {
    void *mapping;
    size_t total_size;
    size_t usable_size;
    void *top;
    struct VoluteStack *next;
} VoluteStack;

typedef struct VoluteStackPool {
    VoluteStack *head;
    size_t count;
    bool atexit_registered;
} VoluteStackPool;

static VoluteStackPool volute_stack_pool = { NULL, 0, false };

static size_t volute_page_size(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (size_t)si.dwPageSize;
#else
    long sz = sysconf(_SC_PAGESIZE);
    return sz > 0 ? (size_t)sz : 4096u;
#endif
}

static size_t volute_round_up(size_t n, size_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

static void volute_stack_unmap(VoluteStack *stack) {
#if defined(_WIN32)
    VirtualFree(stack->mapping, 0, MEM_RELEASE);
#else
    munmap(stack->mapping, stack->total_size);
#endif
    free(stack);
}

static void volute_stack_pool_drain(void) {
    VoluteStack *cur = volute_stack_pool.head;
    while (cur != NULL) {
        VoluteStack *nxt = cur->next;
        volute_stack_unmap(cur);
        cur = nxt;
    }
    volute_stack_pool.head = NULL;
    volute_stack_pool.count = 0;
}

static VoluteStack *volute_stack_acquire(size_t requested) {
    size_t page = volute_page_size();
    if (requested > SIZE_MAX - 2u * page) {
        fprintf(stderr, "volute: fiber stack size overflow (%zu bytes)\n", requested);
        abort();
    }
    if (requested < VOLUTE_MIN_STACK_SIZE) {
        requested = VOLUTE_MIN_STACK_SIZE;
    }
    size_t usable = volute_round_up(requested, page);

    VoluteStack **link = &volute_stack_pool.head;
    while (*link != NULL) {
        if ((*link)->usable_size == usable) {
            VoluteStack *found = *link;
            *link = found->next;
            found->next = NULL;
            volute_stack_pool.count--;
            return found;
        }
        link = &(*link)->next;
    }

    size_t total = usable + page;
#if defined(_WIN32)
    void *mem = VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (mem == NULL) {
        fprintf(stderr, "volute: failed to allocate fiber stack (%zu bytes)\n", total);
        abort();
    }
    DWORD old_prot = 0;
    if (!VirtualProtect(mem, page, PAGE_NOACCESS, &old_prot)) {
        fprintf(stderr, "volute: failed to protect fiber guard page\n");
        abort();
    }
#else
    void *mem = mmap(
        NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0
    );
    if (mem == MAP_FAILED) {
        fprintf(stderr, "volute: failed to mmap fiber stack (%zu bytes)\n", total);
        abort();
    }
    if (mprotect(mem, page, PROT_NONE) != 0) {
        fprintf(stderr, "volute: failed to protect fiber guard page\n");
        abort();
    }
#endif
    VoluteStack *stack = (VoluteStack *)malloc(sizeof(VoluteStack));
    if (stack == NULL) {
        fprintf(stderr, "volute: out of memory allocating stack metadata\n");
        abort();
    }
    stack->mapping = mem;
    stack->total_size = total;
    stack->usable_size = usable;
    stack->top = (uint8_t *)mem + total;
    stack->next = NULL;
    if (!volute_stack_pool.atexit_registered) {
        volute_stack_pool.atexit_registered = true;
        atexit(volute_stack_pool_drain);
    }
    return stack;
}

static void volute_stack_release(VoluteStack *stack) {
    if (stack == NULL) {
        return;
    }
    if (volute_stack_pool.count < VOLUTE_STACK_POOL_CAP) {
        stack->next = volute_stack_pool.head;
        volute_stack_pool.head = stack;
        volute_stack_pool.count++;
        return;
    }
    volute_stack_unmap(stack);
}

/*
 * Fiber, Continuation, Task, and Trampoline structures
 */

typedef enum VoluteFiberState {
    VOLUTE_FIBER_READY = 0,
    VOLUTE_FIBER_SUSPENDED = 1,
    VOLUTE_FIBER_DONE = 2,
    VOLUTE_FIBER_UNWOUND = 3,
} VoluteFiberState;

typedef struct VoluteFiber {
    VoluteFcontext ctx;
    VoluteFcontext caller_ctx;
    VoluteStack *stack;
    VoluteFiberState state;
    uintptr_t root_cfa;
    VoluteTaskEntryFn entry_fn;
    struct VoluteTask *start_task;
    void *body_ptr;
    VoluteAwaitThunkFn suspend_thunk;
    void *suspend_args;
    void *resume_slot;
    size_t value_size;
    VoluteDropFn resume_drop_fn;
    struct _Unwind_Exception unwind_exc;
    struct VoluteFiber *next_ready;
} VoluteFiber;

typedef struct VoluteCont {
    VoluteFiber *fiber;
    void *resume_slot;
    size_t value_size;
    uint8_t consumed;
} VoluteCont;

typedef enum VoluteTaskKind {
    VOLUTE_TASK_START = 0,
    VOLUTE_TASK_RESUME = 1,
} VoluteTaskKind;

typedef struct VoluteTask {
    VoluteTaskKind kind;
    uint8_t consumed;
    size_t payload_size;
    size_t payload_offset;
    size_t stack_size;
    VoluteTaskEntryFn entry_fn;
    VoluteDropFn drop_fn;
    VoluteFiber *fiber;
    void *resume_slot;
} VoluteTask;

typedef struct VoluteTrampoline {
    VoluteFiber *head;
    VoluteFiber *tail;
} VoluteTrampoline;

static VoluteFiber *volute_current_fiber = NULL;
static VoluteTrampoline *volute_current_trampoline = NULL;

static const _Unwind_Exception_Class VOLUTE_UNWIND_CLASS =
    ((uint64_t)'V' << 56) | ((uint64_t)'O' << 48) | ((uint64_t)'L' << 40) |
    ((uint64_t)'U' << 32) | ((uint64_t)'T' << 24) | ((uint64_t)'E' << 16) |
    ((uint64_t)'U' << 8) | ((uint64_t)'W');

static void volute_fiber_destroy(VoluteFiber *fiber) {
    if (fiber->start_task != NULL) {
        volute_free(fiber->start_task);
        fiber->start_task = NULL;
    }
    volute_stack_release(fiber->stack);
    fiber->stack = NULL;
    volute_free(fiber);
}

static void volute_fiber_entry(VoluteTransfer tr) {
    VoluteFiber *fiber = (VoluteFiber *)tr.data;
    volatile uintptr_t anchor = 0;
    fiber->caller_ctx = tr.fctx;
    fiber->root_cfa = (uintptr_t)&anchor;
    fiber->entry_fn(fiber->body_ptr);
    fiber->state = VOLUTE_FIBER_DONE;
    volute_fcontext_jump(fiber->caller_ctx, fiber);
    abort();
}

static void volute_unwind_cleanup(
    _Unwind_Reason_Code reason, struct _Unwind_Exception *exc
) {
    (void)reason;
    (void)exc;
}

static _Unwind_Reason_Code volute_unwind_stop(
    int version,
    _Unwind_Action actions,
    _Unwind_Exception_Class exc_class,
    struct _Unwind_Exception *exc,
    struct _Unwind_Context *context,
    void *stop_param
) {
    (void)version;
    (void)exc_class;
    (void)exc;
    VoluteFiber *fiber = (VoluteFiber *)stop_param;
    uintptr_t cfa = (uintptr_t)_Unwind_GetCFA(context);
    if ((actions & _UA_END_OF_STACK) ||
        (fiber->root_cfa != 0 && cfa > fiber->root_cfa)) {
        fiber->state = VOLUTE_FIBER_UNWOUND;
        volute_fcontext_jump(fiber->caller_ctx, fiber);
        abort();
    }
    return _URC_NO_REASON;
}

static void volute_unwind_ontop(VoluteTransfer tr) {
    VoluteFiber *fiber = (VoluteFiber *)tr.data;
    fiber->caller_ctx = tr.fctx;
    memset(&fiber->unwind_exc, 0, sizeof(fiber->unwind_exc));
    fiber->unwind_exc.exception_class = VOLUTE_UNWIND_CLASS;
    fiber->unwind_exc.exception_cleanup = volute_unwind_cleanup;
    _Unwind_ForcedUnwind(&fiber->unwind_exc, volute_unwind_stop, fiber);
    abort();
}

static void volute_fiber_force_unwind(VoluteFiber *fiber) {
    VoluteFiber *prev_fiber = volute_current_fiber;
    VoluteTrampoline *prev_tr = volute_current_trampoline;
    volute_current_fiber = NULL;
    volute_current_trampoline = NULL;
    volute_fcontext_ontop(fiber->ctx, fiber, volute_unwind_ontop);
    volute_current_fiber = prev_fiber;
    volute_current_trampoline = prev_tr;
    volute_fiber_destroy(fiber);
}

static void volute_trampoline_cleanup(VoluteTrampoline *tr) {
    while (tr->head != NULL) {
        VoluteFiber *f = tr->head;
        tr->head = f->next_ready;
        f->next_ready = NULL;
        if (f->state == VOLUTE_FIBER_SUSPENDED || f->state == VOLUTE_FIBER_READY) {
            if (f->root_cfa != 0) {
                if (f->resume_drop_fn != NULL && f->resume_slot != NULL) {
                    VoluteDropFn drop = f->resume_drop_fn;
                    f->resume_drop_fn = NULL;
                    drop(f->resume_slot);
                }
                volute_fiber_force_unwind(f);
            } else {
                if (f->start_task != NULL && f->start_task->drop_fn != NULL &&
                    f->start_task->payload_size > 0) {
                    f->start_task->drop_fn(f->body_ptr);
                }
                volute_fiber_destroy(f);
            }
        } else {
            volute_fiber_destroy(f);
        }
    }
    tr->tail = NULL;
}

static void volute_trampoline_scope_clear(int *unused) {
    (void)unused;
    volute_current_trampoline = NULL;
}

static void *volute_alloc_cont(VoluteFiber *fiber) {
    uint8_t *raw = (uint8_t *)volute_alloc(
        sizeof(int64_t) + sizeof(VoluteCont), 8, "Cont"
    );
    int64_t *rc = (int64_t *)raw;
    *rc = 1;
    VoluteCont *cont = (VoluteCont *)(raw + sizeof(int64_t));
    cont->fiber = fiber;
    cont->resume_slot = fiber->resume_slot;
    cont->value_size = fiber->value_size;
    cont->consumed = 0;
    return cont;
}

static void volute_trampoline_drive(VoluteFiber *initial) {
    initial->next_ready = NULL;
    if (volute_current_trampoline != NULL) {
        if (volute_current_trampoline->tail != NULL) {
            volute_current_trampoline->tail->next_ready = initial;
        } else {
            volute_current_trampoline->head = initial;
        }
        volute_current_trampoline->tail = initial;
        return;
    }

    __attribute__((cleanup(volute_trampoline_cleanup))) VoluteTrampoline tr = {
        initial, initial
    };

    while (tr.head != NULL) {
        VoluteFiber *fiber = tr.head;
        tr.head = fiber->next_ready;
        if (tr.head == NULL) {
            tr.tail = NULL;
        }
        fiber->next_ready = NULL;

        VoluteFiber *prev_fiber = volute_current_fiber;
        volute_current_fiber = fiber;
        fiber->resume_drop_fn = NULL;
        VoluteTransfer res = volute_fcontext_jump(fiber->ctx, fiber);
        volute_current_fiber = prev_fiber;
        fiber->ctx = res.fctx;

        if (fiber->state == VOLUTE_FIBER_DONE) {
            volute_fiber_destroy(fiber);
        } else if (fiber->state == VOLUTE_FIBER_SUSPENDED) {
            VoluteAwaitThunkFn thunk = fiber->suspend_thunk;
            void *args = fiber->suspend_args;
            void *cont = volute_alloc_cont(fiber);
            __attribute__((cleanup(volute_trampoline_scope_clear))) int scope = 0;
            (void)scope;
            volute_current_trampoline = &tr;
            thunk(args, cont);
        }
    }
}

static void volute_task_release(void *ptr) {
    VoluteTask *task = (VoluteTask *)ptr;
    if (task == NULL) {
        return;
    }
    if (!task->consumed) {
        task->consumed = 1;
        if (task->drop_fn != NULL && task->payload_size > 0) {
            task->drop_fn((uint8_t *)task + task->payload_offset);
        }
        if (task->kind == VOLUTE_TASK_RESUME && task->fiber != NULL) {
            VoluteFiber *fiber = task->fiber;
            task->fiber = NULL;
            volute_fiber_force_unwind(fiber);
        }
    }
    volute_free(task);
}

static void *volute_wrap_task_host_ref(VoluteTask *task) {
    uint8_t *raw = (uint8_t *)volute_alloc(
        sizeof(int64_t) + sizeof(VoluteHostRef), 8, "Task"
    );
    int64_t *rc = (int64_t *)raw;
    *rc = 1;
    VoluteHostRef *ref = (VoluteHostRef *)(raw + sizeof(int64_t));
    ref->value = task;
    ref->release = volute_task_release;
    return ref;
}

static VoluteTask *volute_alloc_task(
    const void *payload_ptr, size_t payload_size, size_t payload_align
) {
    size_t align = payload_align > 8u ? payload_align : 8u;
    size_t off = volute_round_up(sizeof(VoluteTask), align);
    size_t total = off + payload_size;
    VoluteTask *task = (VoluteTask *)volute_alloc(total, align, "VoluteTask");
    memset(task, 0, sizeof(VoluteTask));
    task->payload_size = payload_size;
    task->payload_offset = off;
    if (payload_size > 0 && payload_ptr != NULL) {
        memcpy((uint8_t *)task + off, payload_ptr, payload_size);
    }
    return task;
}

/*
 * Public runtime entrypoints called by emitted LLVM IR
 */

void volute_fiber_suspend(
    VoluteAwaitThunkFn thunk,
    void *args_ptr,
    void *resume_slot,
    size_t value_size
) {
    VoluteFiber *fiber = volute_current_fiber;
    if (fiber == NULL) {
        fprintf(stderr, "volute: await called outside of a Task\n");
        abort();
    }
    fiber->suspend_thunk = thunk;
    fiber->suspend_args = args_ptr;
    fiber->resume_slot = resume_slot;
    fiber->value_size = value_size;
    fiber->state = VOLUTE_FIBER_SUSPENDED;
    VoluteTrampoline *prev_tr = volute_current_trampoline;
    volute_current_trampoline = NULL;
    VoluteTransfer back = volute_fcontext_jump(fiber->caller_ctx, fiber);
    volute_current_trampoline = prev_tr;
    fiber->caller_ctx = back.fctx;
}

void *volute_task_start(
    const void *body_ptr,
    size_t body_size,
    size_t body_align,
    size_t stack_size,
    VoluteTaskEntryFn entry_fn,
    VoluteDropFn drop_fn
) {
    VoluteTask *task = volute_alloc_task(body_ptr, body_size, body_align);
    task->kind = VOLUTE_TASK_START;
    task->stack_size = stack_size;
    task->entry_fn = entry_fn;
    task->drop_fn = drop_fn;
    return volute_wrap_task_host_ref(task);
}

void volute_task_run(void *task_host_ref) {
    VoluteHostRef *ref = (VoluteHostRef *)task_host_ref;
    VoluteTask *task = (VoluteTask *)ref->value;
    if (task == NULL || task->consumed) {
        fprintf(stderr, "volute: Task::run called on an already-consumed Task\n");
        abort();
    }
    task->consumed = 1;
    if (task->kind == VOLUTE_TASK_START) {
        ref->value = NULL;
        VoluteFiber *fiber = (VoluteFiber *)volute_alloc(
            sizeof(VoluteFiber), 16, "VoluteFiber"
        );
        memset(fiber, 0, sizeof(VoluteFiber));
        fiber->stack = volute_stack_acquire(task->stack_size);
        fiber->entry_fn = task->entry_fn;
        fiber->start_task = task;
        fiber->body_ptr =
            task->payload_size > 0 ? (uint8_t *)task + task->payload_offset : NULL;
        fiber->state = VOLUTE_FIBER_READY;
        fiber->ctx = volute_fcontext_make(
            fiber->stack->top, fiber->stack->usable_size, volute_fiber_entry
        );
        volute_trampoline_drive(fiber);
    } else {
        VoluteFiber *fiber = task->fiber;
        task->fiber = NULL;
        if (task->payload_size > 0 && task->resume_slot != NULL) {
            memcpy(
                task->resume_slot,
                (uint8_t *)task + task->payload_offset,
                task->payload_size
            );
            fiber->resume_drop_fn = task->drop_fn;
        }
        task->drop_fn = NULL;
        fiber->state = VOLUTE_FIBER_READY;
        volute_trampoline_drive(fiber);
    }
}

void volute_cont_resume(
    void *cont_ptr,
    const void *value_ptr,
    size_t value_size,
    VoluteDropFn drop_fn
) {
    VoluteCont *cont = (VoluteCont *)cont_ptr;
    if (cont->consumed || cont->fiber == NULL) {
        fprintf(stderr, "volute: Cont::resume called on an already-consumed Cont\n");
        abort();
    }
    cont->consumed = 1;
    VoluteFiber *fiber = cont->fiber;
    cont->fiber = NULL;
    if (value_size > 0 && cont->resume_slot != NULL && value_ptr != NULL) {
        memcpy(cont->resume_slot, value_ptr, value_size);
        fiber->resume_drop_fn = drop_fn;
    }
    fiber->state = VOLUTE_FIBER_READY;
    volute_trampoline_drive(fiber);
}

void *volute_cont_bind(
    void *cont_ptr,
    const void *value_ptr,
    size_t value_size,
    size_t value_align,
    VoluteDropFn drop_fn
) {
    VoluteCont *cont = (VoluteCont *)cont_ptr;
    if (cont->consumed || cont->fiber == NULL) {
        fprintf(stderr, "volute: Cont::bind called on an already-consumed Cont\n");
        abort();
    }
    cont->consumed = 1;
    VoluteFiber *fiber = cont->fiber;
    cont->fiber = NULL;

    VoluteTask *task = volute_alloc_task(value_ptr, value_size, value_align);
    task->kind = VOLUTE_TASK_RESUME;
    task->fiber = fiber;
    task->resume_slot = cont->resume_slot;
    task->drop_fn = drop_fn;
    return volute_wrap_task_host_ref(task);
}

void volute_cont_drop(void *cont_ptr) {
    VoluteCont *cont = (VoluteCont *)cont_ptr;
    if (!cont->consumed && cont->fiber != NULL) {
        cont->consumed = 1;
        VoluteFiber *fiber = cont->fiber;
        cont->fiber = NULL;
        volute_fiber_force_unwind(fiber);
    }
}

typedef struct VoluteDropGuard {
    VoluteFiber *fiber;
    VoluteTrampoline *trampoline;
} VoluteDropGuard;

_Static_assert(sizeof(VoluteDropGuard) == 2 * sizeof(void *), "drop guard layout");

void volute_drop_enter(void *guard_buf) {
    VoluteDropGuard *g = (VoluteDropGuard *)guard_buf;
    g->fiber = volute_current_fiber;
    g->trampoline = volute_current_trampoline;
    volute_current_fiber = NULL;
    volute_current_trampoline = NULL;
}

void volute_drop_exit(const void *guard_buf) {
    const VoluteDropGuard *g = (const VoluteDropGuard *)guard_buf;
    volute_current_fiber = g->fiber;
    volute_current_trampoline = g->trampoline;
}
