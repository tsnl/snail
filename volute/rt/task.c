#include "task.h"

static void vl_task_enqueue(VoluteTask *, VoluteScheduler *);
static void vl_task_remove_ready(VoluteTask *, VoluteScheduler *);
static void vl_task_pop(VoluteTask *);
static void vl_task_unwind(VoluteTask *);
static void vl_task_deliver(VoluteScheduler *, VoluteTicket *);

void volute_scheduler_init(VoluteScheduler *scheduler, VoluteTicket tickets[], size_t count,
                           VoluteWake *wake, void *wake_data) {
    scheduler->first = scheduler->last = NULL;
    scheduler->available = NULL;
    atomic_init(&scheduler->completed, NULL);
    scheduler->running = false;
    scheduler->wake = wake;
    scheduler->wake_data = wake_data;
    for (size_t i = 0; i < count; i++) {
        tickets[i].scheduler = scheduler;
        tickets[i].next = scheduler->available;
        scheduler->available = &tickets[i];
    }
}

bool volute_scheduler_tick(VoluteScheduler *scheduler) {
    if (scheduler->running)
        return false;
    scheduler->running = true;
    VoluteTicket *batch = atomic_exchange_explicit(&scheduler->completed, NULL, memory_order_acquire);
    bool worked = batch != NULL;
    VoluteTicket *first = NULL;
    while (batch) {
        VoluteTicket *next = batch->next;
        batch->next = first;
        first = batch;
        batch = next;
    }
    while (first) {
        VoluteTicket *next = first->next;
        vl_task_deliver(scheduler, first);
        first = next;
    }

    VoluteTask *task = scheduler->first;
    if (task) {
        scheduler->first = task->next;
        if (!scheduler->first)
            scheduler->last = NULL;
        task->next = NULL;
        task->top->step(task, task->top);
        if (task->status == VOLUTE_READY)
            vl_task_enqueue(task, scheduler);
        else if (task->status != VOLUTE_WAITING)
            vl_task_unwind(task);
    }
    scheduler->running = false;
    return worked || task != NULL;
}

VoluteFrame *volute_task_start(VoluteTask *task, VoluteScheduler *scheduler, void *stack,
                               size_t capacity, size_t size, VoluteStep *step, VoluteDrop *drop) {
    size_t padding = (-(uintptr_t)stack) % _Alignof(max_align_t);
    if (!stack || capacity < padding)
        capacity = 0;
    else {
        stack = (unsigned char *)stack + padding;
        capacity -= padding;
    }
    *task = (VoluteTask){.scheduler = scheduler, .stack = stack, .capacity = capacity};
    VoluteFrame *frame = volute_push(task, size, step, drop, 0);
    if (frame)
        vl_task_enqueue(task, scheduler);
    return frame;
}

void volute_task_cancel(VoluteTask *task) {
    if (task->status == VOLUTE_READY)
        vl_task_remove_ready(task, task->scheduler);
    else if (task->status == VOLUTE_WAITING) {
        task->waiting->task = NULL;
        task->waiting = NULL;
    } else
        return;
    task->status = VOLUTE_CANCELLED;
    vl_task_unwind(task);
}

VoluteFrame *volute_push(VoluteTask *task, size_t size, VoluteStep *step, VoluteDrop *drop,
                         unsigned return_pc) {
    const size_t alignment = _Alignof(max_align_t);
    size_t padding = (-task->used) % alignment;
    size_t remaining = task->capacity - task->used;
    if (size < sizeof(VoluteFrame) || padding > remaining || size > remaining - padding) {
        task->status = VOLUTE_STACK_FULL;
        return NULL;
    }
    VoluteFrame *frame = (VoluteFrame *)(task->stack + task->used + padding);
    *frame = (VoluteFrame){.caller = task->top, .step = step, .drop = drop, .return_pc = return_pc};
    task->used += padding + size;
    task->top = frame;
    return frame;
}

void volute_return(VoluteTask *task) {
    if (task->top->caller)
        task->top->caller->pc = task->top->return_pc;
    vl_task_pop(task);
    if (!task->top)
        task->status = VOLUTE_DONE;
}

VoluteTicket *volute_wait(VoluteTask *task, unsigned resume_pc, void *destination) {
    VoluteTicket *ticket = task->scheduler->available;
    if (!ticket) {
        task->status = VOLUTE_TICKETS_FULL;
        return NULL;
    }
    task->scheduler->available = ticket->next;
    ticket->task = task;
    ticket->destination = destination;
    ticket->resume_pc = resume_pc;
    task->waiting = ticket;
    task->status = VOLUTE_WAITING;
    return ticket;
}

void volute_complete(void *userdata, bool ok, uintptr_t value,
                     VoluteAccept *accept, VoluteDispose *dispose) {
    VoluteTicket *ticket = userdata;
    ticket->accept = accept;
    ticket->dispose = dispose;
    ticket->ok = ok;
    ticket->value = value;
    VoluteWake *wake = ticket->scheduler->wake;
    void *wake_data = ticket->scheduler->wake_data;
    _Atomic(VoluteTicket *) *head = &ticket->scheduler->completed;
    VoluteTicket *first = atomic_load_explicit(head, memory_order_relaxed);
    do {
        ticket->next = first;
    } while (!atomic_compare_exchange_weak_explicit(head, &first, ticket,
                                                     memory_order_release, memory_order_relaxed));
    if (wake)
        wake(wake_data);
}

static void vl_task_enqueue(VoluteTask *task, VoluteScheduler *scheduler) {
    task->next = NULL;
    if (scheduler->last)
        scheduler->last->next = task;
    else
        scheduler->first = task;
    scheduler->last = task;
}

static void vl_task_remove_ready(VoluteTask *task, VoluteScheduler *scheduler) {
    VoluteTask *previous = NULL;
    for (VoluteTask *t = scheduler->first; t; t = t->next) {
        if (t == task) {
            if (previous)
                previous->next = t->next;
            else
                scheduler->first = t->next;
            if (scheduler->last == t)
                scheduler->last = previous;
            t->next = NULL;
            return;
        }
        previous = t;
    }
}

static void vl_task_pop(VoluteTask *task) {
    VoluteFrame *frame = task->top;
    task->used = (size_t)((unsigned char *)frame - task->stack);
    task->top = frame->caller;
}

static void vl_task_unwind(VoluteTask *task) {
    while (task->top) {
        if (task->top->drop)
            task->top->drop(task->top);
        vl_task_pop(task);
    }
}

static void vl_task_deliver(VoluteScheduler *scheduler, VoluteTicket *ticket) {
    VoluteTask *task = ticket->task;
    if (task && ticket->ok) {
        if (ticket->accept)
            ticket->accept(ticket->destination, ticket->value);
        task->top->pc = ticket->resume_pc;
        task->status = VOLUTE_READY;
        vl_task_enqueue(task, scheduler);
    } else {
        if (ticket->dispose)
            ticket->dispose(ticket->value);
        if (task) {
            task->status = VOLUTE_FAILED;
            vl_task_unwind(task);
        }
    }
    if (task)
        task->waiting = NULL;
    ticket->next = scheduler->available;
    scheduler->available = ticket;
}
