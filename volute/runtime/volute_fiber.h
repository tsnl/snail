#ifndef VOLUTE_FIBER_H
#define VOLUTE_FIBER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *VoluteFcontext;

typedef struct VoluteTransfer {
    VoluteFcontext fctx;
    void *data;
} VoluteTransfer;

typedef void (*VoluteTaskEntryFn)(void *body_ptr);
typedef void (*VoluteDropFn)(void *value_ptr);
typedef void (*VoluteAwaitThunkFn)(void *args_ptr, void *cont_ptr);

VoluteTransfer volute_fcontext_jump(VoluteFcontext to, void *vp);
VoluteTransfer volute_fcontext_ontop(
    VoluteFcontext to,
    void *vp,
    void (*fn)(VoluteTransfer)
);
VoluteFcontext volute_fcontext_make(
    void *sp,
    size_t size,
    void (*fn)(VoluteTransfer)
);

void volute_fiber_suspend(
    VoluteAwaitThunkFn thunk,
    void *args_ptr,
    void *resume_slot,
    size_t value_size
);
void *volute_task_start(
    const void *body_ptr,
    size_t body_size,
    size_t body_align,
    size_t stack_size,
    VoluteTaskEntryFn entry_fn,
    VoluteDropFn drop_fn
);
void volute_task_run(void *task_host_ref);
void volute_cont_resume(
    void *cont_ptr,
    const void *value_ptr,
    size_t value_size,
    VoluteDropFn drop_fn
);
void *volute_cont_bind(
    void *cont_ptr,
    const void *value_ptr,
    size_t value_size,
    size_t value_align,
    VoluteDropFn drop_fn
);
void volute_cont_drop(void *cont_ptr);
void volute_drop_enter(void *guard_buf);
void volute_drop_exit(const void *guard_buf);

#ifdef __cplusplus
}
#endif

#endif
