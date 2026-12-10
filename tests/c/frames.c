#include "Main.h"

#include <assert.h>
#include <stdlib.h>

typedef void MapCallback(bool ok, const char *message, void *userdata1, void *userdata2);

typedef struct {
    MapCallback *callback;
    void *userdata1, *userdata2;
} MapCallbackInfo;

typedef struct {
    unsigned releases;
    VoluteTicket *pending;
    MapCallbackInfo mapping;
} Buffer;

static Buffer buffers[16];
static unsigned acquired;
static bool defer_acquire, defer_map;

static void release(void *ptr) {
    Buffer *b = ptr;
    assert(b->releases++ == 0);
}

static void discard(uintptr_t value) {
    release((void *)value);
}

static void accept_buffer(void *dst, uintptr_t value) {
    get_buffer_store(dst, (VoluteHostRef){(void *)value, release});
}

void get_buffer(VoluteTicket *ticket) {
    Buffer *b = &buffers[acquired++];
    if (defer_acquire)
        b->pending = ticket;
    else
        volute_complete(ticket, true, (uintptr_t)b, accept_buffer, discard);
}

static void set_pixel(void *dst, uintptr_t value) {
    *(uint32_t *)dst = (uint32_t)value;
}

static void mapped(bool ok, const char *message, void *userdata1, void *userdata2) {
    (void)message;
    (void)userdata2;
    volute_complete(userdata1, ok, 21, set_pixel, NULL);
}

static void finish_map(Buffer *buffer, bool ok) {
    MapCallbackInfo info = buffer->mapping;
    info.callback(ok, ok ? "" : "map failed", info.userdata1, info.userdata2);
}

static void register_map(Buffer *buffer, MapCallbackInfo info) {
    buffer->mapping = info;
    if (!defer_map)
        finish_map(buffer, true);
}

void map_buffer(VoluteTicket *ticket, void *handle) {
    register_map(handle, (MapCallbackInfo){.callback = mapped, .userdata1 = ticket});
}

static void drain(VoluteScheduler *s) {
    while (volute_scheduler_tick(s)) {}
}

int main(void) {
    VoluteScheduler s;
    VoluteTicket tickets[2];
    volute_scheduler_init(&s, tickets, 2, NULL, NULL);
    VoluteTask one, two;
    unsigned char *a = malloc(65536), *b = malloc(65536);
    assert(a && b);
    uint32_t x = 0, y = 0;

    defer_map = true;
    volute_main_start(&one, &s, a, 65536, &x);
    drain(&s);
    assert(one.status == VOLUTE_WAITING && buffers[0].mapping.callback);
    size_t suspended_size = one.used;

    defer_map = false;
    volute_main_start(&two, &s, b, 65536, &y);
    drain(&s);
    assert(two.status == VOLUTE_DONE && y == 42 && buffers[1].releases == 1);
    assert(one.status == VOLUTE_WAITING && x == 0 && buffers[0].releases == 0);
    finish_map(&buffers[0], true);
    drain(&s);
    assert(one.status == VOLUTE_DONE && x == 42 && buffers[0].releases == 1);

    defer_map = true;
    volute_main_start(&one, &s, a, 65536, NULL);
    drain(&s);
    finish_map(&buffers[2], false);
    drain(&s);
    assert(one.status == VOLUTE_FAILED && buffers[2].releases == 1);

    volute_main_start(&one, &s, a, 65536, NULL);
    drain(&s);
    volute_task_cancel(&one);
    assert(buffers[3].releases == 1);
    finish_map(&buffers[3], true);
    drain(&s);

    defer_acquire = true;
    volute_main_start(&one, &s, a, 65536, NULL);
    drain(&s);
    volute_task_cancel(&one);
    volute_complete(buffers[4].pending, true, (uintptr_t)&buffers[4], accept_buffer, discard);
    drain(&s);
    assert(buffers[4].releases == 1);

    volute_main_start(&one, &s, a, 65536, NULL);
    drain(&s);
    volute_complete(buffers[5].pending, true, (uintptr_t)&buffers[5], accept_buffer, discard);
    assert(volute_scheduler_tick(&s));
    assert(one.status == VOLUTE_READY && buffers[5].releases == 0);
    volute_task_cancel(&one);
    assert(buffers[5].releases == 1);

    defer_acquire = false;
    take_buffer_result result;
    take_buffer_start(&one, &s, a, 65536, &result);
    drain(&s);
    assert(one.status == VOLUTE_DONE && buffers[6].releases == 0);
    take_buffer_drop_result(&result);
    assert(buffers[6].releases == 1);
    take_buffer_start(&one, &s, a, 65536, NULL);
    drain(&s);
    assert(one.status == VOLUTE_DONE && buffers[7].releases == 1);

    volute_main_start(&one, &s, a, suspended_size - 1, NULL);
    drain(&s);
    assert(one.status == VOLUTE_STACK_FULL && buffers[8].releases == 1);
    assert(volute_report_leaks() == 0);
    free(a);
    free(b);
}
