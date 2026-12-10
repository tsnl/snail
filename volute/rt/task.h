#ifndef VOLUTE_TASK_H
#define VOLUTE_TASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

typedef struct VoluteScheduler VoluteScheduler;
typedef struct VoluteTask VoluteTask;
typedef struct VoluteFrame VoluteFrame;
typedef struct VoluteTicket VoluteTicket;

typedef void VoluteWake(void *userdata);
typedef void VoluteStep(VoluteTask *, VoluteFrame *);
typedef void VoluteDrop(VoluteFrame *);
typedef void VoluteAccept(void *destination, uintptr_t value);
typedef void VoluteDispose(uintptr_t value);

typedef enum {
    VOLUTE_READY,
    VOLUTE_WAITING,
    VOLUTE_DONE,
    VOLUTE_FAILED,
    VOLUTE_CANCELLED,
    VOLUTE_STACK_FULL,
    VOLUTE_TICKETS_FULL
} VoluteStatus;

struct VoluteFrame {
    VoluteFrame *caller;
    VoluteStep *step;
    VoluteDrop *drop;
    unsigned pc;
    unsigned return_pc;
};

struct VoluteTask {
    VoluteScheduler *scheduler;
    unsigned char *stack;
    size_t used;
    size_t capacity;
    VoluteFrame *top;
    VoluteTicket *waiting;
    VoluteTask *next;
    VoluteStatus status;
};

struct VoluteTicket {
    VoluteScheduler *scheduler;
    VoluteTicket *next;
    VoluteTask *task;
    unsigned resume_pc;
    void *destination;
    VoluteAccept *accept;
    VoluteDispose *dispose;
    uintptr_t value;
    bool ok;
};

struct VoluteScheduler {
    VoluteTask *first;
    VoluteTask *last;
    VoluteTicket *available;
    _Atomic(VoluteTicket *) completed;
    VoluteWake *wake;
    void *wake_data;
    bool running;
};

void volute_scheduler_init(VoluteScheduler *, VoluteTicket tickets[], size_t count,
                           VoluteWake *, void *wake_data);
bool volute_scheduler_tick(VoluteScheduler *);
VoluteFrame *volute_task_start(VoluteTask *, VoluteScheduler *, void *stack,
                               size_t capacity, size_t size, VoluteStep *, VoluteDrop *);
void volute_task_cancel(VoluteTask *);

VoluteFrame *volute_push(VoluteTask *, size_t size, VoluteStep *, VoluteDrop *, unsigned return_pc);
void volute_return(VoluteTask *);
VoluteTicket *volute_wait(VoluteTask *, unsigned resume_pc, void *destination);

/* A host registration owns one completion. This is the only foreign-thread entry. */
void volute_complete(void *userdata, bool ok, uintptr_t value, VoluteAccept *, VoluteDispose *);

#endif
