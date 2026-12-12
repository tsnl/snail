#include "volute_runtime.h"

typedef struct VlBlock {
    struct VlBlock *prev;
    struct VlBlock *next;
    void *raw;
    uintptr_t data;
    uintptr_t size;
    const char *type_name;
} VlBlock;

static VlBlock *vl_blocks = NULL;

uintptr_t vl_alloc(uintptr_t size, uintptr_t align, const char *type_name) {
    uintptr_t eff = align < _Alignof(VlBlock) ? _Alignof(VlBlock) : align;
    if ((eff & (eff - 1)) != 0) abort();
    uintptr_t header = sizeof(VlBlock) + (eff - 1);
    if (size > UINTPTR_MAX - header) abort();
    void *raw = malloc((size_t)(header + size));
    if (!raw) abort();
    uintptr_t aligned = ((uintptr_t)raw + sizeof(VlBlock) + (eff - 1)) & ~(eff - 1);
    VlBlock *block = (VlBlock *)(aligned - sizeof(VlBlock));
    block->prev = NULL;
    block->next = vl_blocks;
    block->raw = raw;
    block->data = aligned;
    block->size = size;
    block->type_name = type_name ? type_name : "unknown";
    if (vl_blocks) vl_blocks->prev = block;
    vl_blocks = block;
    return aligned;
}

void vl_free(uintptr_t ptr) {
    if (!ptr) return;
    VlBlock *block = (VlBlock *)(ptr - sizeof(VlBlock));
    if (block->prev) {
        block->prev->next = block->next;
    } else {
        vl_blocks = block->next;
    }
    if (block->next) block->next->prev = block->prev;
    free(block->raw);
}

size_t vl_report_leaks(void) {
    size_t count = 0;
    for (VlBlock *b = vl_blocks; b; b = b->next) {
        fprintf(stderr, "leak: %" PRIuPTR " bytes at 0x%" PRIxPTR " (%s)\n",
                b->size, b->data, b->type_name);
        ++count;
    }
    return count;
}

size_t volute_report_leaks(void) {
    return vl_report_leaks();
}

static void vl_put_span(uintptr_t out, uintptr_t data, uintptr_t len) {
    vl_put_word(out, data);
    vl_put_word(out + sizeof(uintptr_t), len);
    vl_put_word(out + 2 * sizeof(uintptr_t), 0);
}

static void volute_write_text_span(uintptr_t out, const char *src, size_t len) {
    if (len == 0) {
        vl_put_span(out, 0, 0);
        return;
    }
    void *buf = malloc(len);
    if (!buf) abort();
    memcpy(buf, src, len);
    vl_put_span(out, (uintptr_t)buf, len);
}

uint32_t volute_text_eq(uint64_t a_ptr, uint64_t b_ptr) {
    uintptr_t a_len = vl_get_word((uintptr_t)a_ptr + sizeof(uintptr_t));
    uintptr_t b_len = vl_get_word((uintptr_t)b_ptr + sizeof(uintptr_t));
    if (a_len != b_len) return 0;
    if (a_len == 0) return 1;
    uintptr_t a_data = vl_get_word((uintptr_t)a_ptr);
    uintptr_t b_data = vl_get_word((uintptr_t)b_ptr);
    return memcmp((const void *)a_data, (const void *)b_data, (size_t)a_len) == 0 ? 1u : 0u;
}

void volute_text_concat(uintptr_t out, uint64_t a_ptr, uint64_t b_ptr) {
    uintptr_t a_data = vl_get_word((uintptr_t)a_ptr);
    uintptr_t a_len = vl_get_word((uintptr_t)a_ptr + sizeof(uintptr_t));
    uintptr_t b_data = vl_get_word((uintptr_t)b_ptr);
    uintptr_t b_len = vl_get_word((uintptr_t)b_ptr + sizeof(uintptr_t));
    if (a_len > UINTPTR_MAX - b_len) abort();
    uintptr_t total = a_len + b_len;
    if (total == 0) {
        vl_put_span(out, 0, 0);
        return;
    }
    char *buf = malloc((size_t)total);
    if (!buf) abort();
    if (a_len) memcpy(buf, (const void *)a_data, (size_t)a_len);
    if (b_len) memcpy(buf + a_len, (const void *)b_data, (size_t)b_len);
    vl_put_span(out, (uintptr_t)buf, total);
}

void volute_format_i64(uintptr_t out, uint64_t value) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%" PRId64, vl_i64(value));
    if (n < 0 || (size_t)n >= sizeof buf) abort();
    volute_write_text_span(out, buf, (size_t)n);
}

void volute_format_u64(uintptr_t out, uint64_t value) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%" PRIu64, value);
    if (n < 0 || (size_t)n >= sizeof buf) abort();
    volute_write_text_span(out, buf, (size_t)n);
}

static void volute_format_float(uintptr_t out, double value, const char *fmt) {
    if (isnan(value)) {
        volute_write_text_span(out, "NaN", 3);
        return;
    }
    if (isinf(value)) {
        if (value < 0) {
            volute_write_text_span(out, "-Infinity", 9);
        } else {
            volute_write_text_span(out, "Infinity", 8);
        }
        return;
    }
    if (value == 0.0) {
        volute_write_text_span(out, "0", 1);
        return;
    }
    char buf[64];
    int n = snprintf(buf, sizeof buf, fmt, value);
    if (n < 0 || (size_t)n >= sizeof buf) abort();
    volute_write_text_span(out, buf, (size_t)n);
}

void volute_format_f32(uintptr_t out, float value) {
    volute_format_float(out, (double)value, "%.7g");
}

void volute_format_f64(uintptr_t out, double value) {
    volute_format_float(out, value, "%.15g");
}

void volute_runtime__print_utf8(uint64_t span_ptr) {
    uintptr_t data = vl_get_word((uintptr_t)span_ptr);
    uintptr_t len = vl_get_word((uintptr_t)span_ptr + sizeof(uintptr_t));
    if (!len) return;
    fwrite((const void *)data, 1, (size_t)len, stdout);
    fflush(stdout);
}

#ifndef VOLUTE_NO_MAIN
int main(void) {
    volute_run();
    volute_report_leaks();
    return 0;
}
#endif
