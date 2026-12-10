#include <stdint.h>
#include <stdio.h>
#include <string.h>

void volute_run(void);
size_t volute_report_leaks(void);

void volute_runtime__print_utf8(uintptr_t text) {
    uintptr_t span[2];
    memcpy(span, (const void *)text, sizeof span);
    if (span[1]) fwrite((const void *)span[0], 1, span[1], stdout);
    fflush(stdout);
}

int main(void) {
    volute_run();
    volute_report_leaks();
    return 0;
}
