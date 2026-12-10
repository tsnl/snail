#include "task.h"
#include <stdlib.h>

void volute_main_start(VoluteTask *, VoluteScheduler *, void *, size_t, void *);

typedef struct {
    VoluteScheduler scheduler;
    VoluteTicket ticket;
    VoluteTask task;
    void *stack;
} MainTask;

static void start_main(MainTask *main_task, VoluteWake *wake, void *data) {
    const size_t capacity = 1024 * 1024;
    main_task->stack = malloc(capacity);
    volute_scheduler_init(&main_task->scheduler, &main_task->ticket, 1, wake, data);
    volute_main_start(&main_task->task, &main_task->scheduler, main_task->stack, capacity, NULL);
}

static int finish_main(MainTask *main_task) {
    free(main_task->stack);
    volute_report_leaks();
    if (main_task->task.status == VOLUTE_DONE)
        return EXIT_SUCCESS;
    fprintf(stderr, "Volute task stopped with status %d\n", main_task->task.status);
    return EXIT_FAILURE;
}

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

static void turn(void *data) {
    MainTask *main_task = data;
    for (unsigned i = 0; i < 128 && volute_scheduler_tick(&main_task->scheduler); i++) {}
    if (main_task->task.status != VOLUTE_READY && main_task->task.status != VOLUTE_WAITING) {
        emscripten_cancel_main_loop();
        exit(finish_main(main_task));
    }
}

int main(void) {
    static MainTask main_task;
    start_main(&main_task, NULL, NULL);
    emscripten_set_main_loop_arg(turn, &main_task, 60, 0);
    return 0;
}
#else
#include <threads.h>

typedef struct {
    mtx_t lock;
    cnd_t condition;
    bool signaled;
} WakeEvent;

static void notify(void *data) {
    WakeEvent *event = data;
    mtx_lock(&event->lock);
    event->signaled = true;
    cnd_signal(&event->condition);
    mtx_unlock(&event->lock);
}

int main(void) {
    /* A provider can still be returning from notify when the task terminates. */
    static WakeEvent event;
    if (mtx_init(&event.lock, mtx_plain) != thrd_success || cnd_init(&event.condition) != thrd_success)
        return EXIT_FAILURE;
    MainTask main_task;
    start_main(&main_task, notify, &event);
    for (;;) {
        if (volute_scheduler_tick(&main_task.scheduler))
            continue;
        if (main_task.task.status != VOLUTE_WAITING)
            return finish_main(&main_task);
        mtx_lock(&event.lock);
        while (!event.signaled)
            cnd_wait(&event.condition, &event.lock);
        event.signaled = false;
        mtx_unlock(&event.lock);
    }
}
#endif
