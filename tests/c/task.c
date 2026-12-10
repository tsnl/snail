#include "task.h"

#include <assert.h>
#include <stdlib.h>
#ifdef VOLUTE_TEST_THREADS
#include <pthread.h>
#endif

typedef struct {
    unsigned accepts, disposes, drops, returns;
    VoluteTicket *pending;
    bool immediate;
} Host;

typedef struct {
    VoluteFrame frame;
    Host *host;
    unsigned result;
    unsigned *borrow;
} Invocation;

static void wake(void *data) {
    (*(unsigned *)data)++;
}

static void accept(void *dst, uintptr_t payload) {
    Host *host = (Host *)payload;
    host->accepts++;
    *(unsigned *)dst = 42;
}

static void dispose(uintptr_t payload) {
    ((Host *)payload)->disposes++;
}

static void mapped(bool ok, void *userdata1, void *userdata2) {
    volute_complete(userdata1, ok, (uintptr_t)userdata2, accept, dispose);
}

static void drop(VoluteFrame *frame) {
    ((Invocation *)frame)->host->drops++;
}

static void leaf(VoluteTask *task, VoluteFrame *frame) {
    Invocation *self = (Invocation *)frame;
    if (frame->pc == 0) {
        VoluteTicket *ticket = volute_wait(task, 1, self->borrow);
        if (ticket) {
            self->host->pending = ticket;
            if (self->host->immediate) {
                mapped(true, ticket, self->host);
                assert(!volute_scheduler_tick(task->scheduler));
                assert(*self->borrow == 10);
            }
        }
    } else {
        assert(*self->borrow == 42);
        self->host->returns++;
        volute_return(task);
    }
}

static void root(VoluteTask *task, VoluteFrame *frame) {
    Invocation *self = (Invocation *)frame;
    if (frame->pc == 0) {
        Invocation *child = (Invocation *)volute_push(task, sizeof *child, leaf, drop, 1);
        if (child) {
            self->result = 10;
            child->host = self->host;
            child->borrow = &self->result;
        }
    } else {
        assert(self->result == 42);
        self->host->returns++;
        volute_return(task);
    }
}

#ifdef VOLUTE_TEST_THREADS
static void *complete_from_worker(void *data) {
    Host *host = data;
    mapped(true, host->pending, host);
    return NULL;
}
#endif

enum Timing { IMMEDIATE, DEFERRED, WORKER, FAILURE, CANCEL_BEFORE, CANCEL_AFTER, CANCEL_READY };

static void exercise(enum Timing timing, size_t capacity, size_t count, VoluteStatus status) {
    VoluteScheduler scheduler;
    VoluteTicket ticket;
    unsigned wakes = 0;
    volute_scheduler_init(&scheduler, &ticket, count, wake, &wakes);
    VoluteTask task;
    Host host = {.immediate = timing == IMMEDIATE};
    void *stack = malloc(capacity);
    assert(stack);
    Invocation *first = (Invocation *)volute_task_start(&task, &scheduler, stack, capacity,
                                                        sizeof *first, root, drop);
    if (first)
        first->host = &host;
    if (timing == CANCEL_READY)
        volute_task_cancel(&task);
    while (volute_scheduler_tick(&scheduler)) {}
    if (task.status == VOLUTE_WAITING) {
        if (timing == FAILURE)
            mapped(false, host.pending, &host);
        else if (timing == CANCEL_BEFORE || timing == CANCEL_AFTER) {
            if (timing == CANCEL_BEFORE)
                volute_task_cancel(&task);
            mapped(true, host.pending, &host);
            volute_task_cancel(&task);
            free(stack);
            stack = NULL;
        }
#ifdef VOLUTE_TEST_THREADS
        else if (timing == WORKER) {
            pthread_t worker;
            assert(pthread_create(&worker, NULL, complete_from_worker, &host) == 0);
            assert(pthread_join(worker, NULL) == 0);
        }
#endif
        else
            mapped(true, host.pending, &host);
    }
    while (volute_scheduler_tick(&scheduler)) {}
    assert(task.status == status && task.top == NULL && task.used == 0);
    assert(host.accepts == (unsigned)(status == VOLUTE_DONE));
    assert(host.returns == (status == VOLUTE_DONE ? 2u : 0u));
    assert(host.disposes == (unsigned)(timing == FAILURE || timing == CANCEL_BEFORE || timing == CANCEL_AFTER));
    unsigned expected_drops = status == VOLUTE_DONE || !first ? 0 :
                              status == VOLUTE_STACK_FULL || timing == CANCEL_READY ? 1 : 2;
    assert(host.drops == expected_drops);
    assert(wakes == (host.pending != NULL));
    assert(scheduler.available == (count ? &ticket : NULL));
    free(stack);
}

typedef struct {
    VoluteFrame frame;
    unsigned *sequence;
} Waiter;

static void check_order(void *destination, uintptr_t value) {
    assert(++*(unsigned *)destination == (unsigned)value);
}

static void wait_once(VoluteTask *task, VoluteFrame *frame) {
    if (frame->pc)
        volute_return(task);
    else
        assert(volute_wait(task, 1, ((Waiter *)frame)->sequence));
}

static void ticket_order(void) {
    VoluteScheduler scheduler;
    VoluteTicket tickets[2];
    volute_scheduler_init(&scheduler, tickets, 2, NULL, NULL);
    VoluteTask tasks[2];
    void *stacks[2];
    unsigned sequence = 0;
    for (size_t i = 0; i < 2; i++) {
        stacks[i] = malloc(128);
        assert(stacks[i]);
        Waiter *root = (Waiter *)volute_task_start(&tasks[i], &scheduler, (char *)stacks[i] + 1,
                                                  127, sizeof *root, wait_once, NULL);
        assert(root && (uintptr_t)root % _Alignof(max_align_t) == 0);
        root->sequence = &sequence;
    }
    while (volute_scheduler_tick(&scheduler)) {}
    volute_complete(tasks[1].waiting, true, 1, check_order, NULL);
    volute_complete(tasks[0].waiting, true, 2, check_order, NULL);
    while (volute_scheduler_tick(&scheduler)) {}
    assert(sequence == 2);
    for (size_t i = 0; i < 2; i++) {
        assert(tasks[i].status == VOLUTE_DONE && tasks[i].used == 0);
        free(stacks[i]);
    }
}

int main(void) {
    ticket_order();
    exercise(IMMEDIATE, 512, 1, VOLUTE_DONE);
    exercise(DEFERRED, 512, 1, VOLUTE_DONE);
#ifdef VOLUTE_TEST_THREADS
    exercise(WORKER, 512, 1, VOLUTE_DONE);
#endif
    exercise(FAILURE, 512, 1, VOLUTE_FAILED);
    exercise(CANCEL_BEFORE, 512, 1, VOLUTE_CANCELLED);
    exercise(CANCEL_AFTER, 512, 1, VOLUTE_CANCELLED);
    exercise(CANCEL_READY, 512, 1, VOLUTE_CANCELLED);
    exercise(DEFERRED, 1, 1, VOLUTE_STACK_FULL);
    exercise(DEFERRED, sizeof(Invocation), 1, VOLUTE_STACK_FULL);
    exercise(DEFERRED, 512, 0, VOLUTE_TICKETS_FULL);
}
