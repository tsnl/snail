#ifndef VOLUTE_RUNTIME_H
#define VOLUTE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifndef VOLUTE_HOST_REF_DEFINED
#define VOLUTE_HOST_REF_DEFINED
typedef struct {
    void *value;
    void (*release)(void *);
} VoluteHostRef;
#endif

typedef struct {
    const uint8_t *data;
    size_t len;
    void *box;
} VoluteSpan;

/* Shared tracked aligned heap allocator (defined in volute_runtime.c). */
void *volute_alloc(size_t size, size_t align, const char *type_name);
void volute_free(void *ptr);
void volute_release_host_ref(const VoluteHostRef *ref);
size_t volute_report_leaks(void);

/* Core host I/O and text helpers (defined in volute_runtime.c). */
void volute_runtime__print_utf8(const VoluteSpan *span);
uint32_t volute_text_eq(const VoluteSpan *a, const VoluteSpan *b);
void volute_text_concat(VoluteSpan *out, const VoluteSpan *a, const VoluteSpan *b);
void volute_format_i64(VoluteSpan *out, int64_t value);
void volute_format_u64(VoluteSpan *out, uint64_t value);
void volute_format_f32(VoluteSpan *out, float value);
void volute_format_f64(VoluteSpan *out, double value);

/* Generated entrypoints when a module exports `main`. */
void volute_run(void);

#endif
