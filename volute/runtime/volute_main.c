#include "volute_runtime.h"

int main(void) {
    volute_run();
    volute_report_leaks();
    return 0;
}
