#include "volute_runtime.h"

/* Native C runtime: UTF-8 output to stdout. */

void volute_runtime__print_utf8(uintptr_t span_ptr) {
    uintptr_t data = vl_get_word(span_ptr);
    uintptr_t len = vl_get_word(span_ptr + sizeof(uintptr_t));
    if (!len) return;
    fwrite((const void *)data, 1, (size_t)len, stdout);
    fflush(stdout);
}
