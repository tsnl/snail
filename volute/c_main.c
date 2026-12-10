#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

EM_JS(void, vl_write_utf8, (const char *data, size_t size), {
    const start = Number(data);
    const bytes = HEAPU8.subarray(start, start + Number(size));
    if (typeof process === "object" && process.versions && process.versions.node) {
        process.stdout.write(Buffer.from(bytes));
    } else {
        Module["voluteWrite"](new TextDecoder("utf-8", {ignoreBOM: true}).decode(bytes));
    }
});
#endif

void volute_run(void);
size_t volute_report_leaks(void);

void volute_runtime__print_utf8(uintptr_t text) {
    uintptr_t span[2];
    memcpy(span, (const void *)text, sizeof span);
    if (!span[1]) return;
#ifdef __EMSCRIPTEN__
    vl_write_utf8((const char *)span[0], span[1]);
#else
    fwrite((const void *)span[0], 1, span[1], stdout);
    fflush(stdout);
#endif
}

#ifdef VOLUTE_MAIN_TASK
#include "rt/task_main.h"
#else
int main(void) {
    volute_run();
    volute_report_leaks();
    return 0;
}
#endif
