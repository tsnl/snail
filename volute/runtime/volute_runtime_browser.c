#include "volute_runtime.h"

/* Browser/Emscripten C runtime: UTF-8 output via Module.voluteWrite or stdout. */

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

EM_JS(void, vl_js_write_utf8, (const char *data, size_t size), {
    const start = Number(data);
    const bytes = HEAPU8.subarray(start, start + Number(size));
    if (typeof process === "object" && process.versions && process.versions.node) {
        process.stdout.write(Buffer.from(bytes));
    } else if (typeof Module["voluteWrite"] === "function") {
        Module["voluteWrite"](new TextDecoder("utf-8", {ignoreBOM: true}).decode(bytes));
    } else {
        console.log(new TextDecoder("utf-8", {ignoreBOM: true}).decode(bytes));
    }
});

void volute_runtime__print_utf8(uintptr_t span_ptr) {
    uintptr_t data = vl_get_word(span_ptr);
    uintptr_t len = vl_get_word(span_ptr + sizeof(uintptr_t));
    if (!len) return;
    vl_js_write_utf8((const char *)data, (size_t)len);
}

#else
#error "volute_runtime_browser.c must be compiled with Emscripten (emcc)"
#endif
