#ifndef VOLUTE_RUNTIME_H
#define VOLUTE_RUNTIME_H

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
               FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53,
               "Volute requires 8-bit bytes and IEEE binary32 and binary64");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Volute data uses little-endian byte order
#endif

#ifndef VOLUTE_HOST_REF_DEFINED
#define VOLUTE_HOST_REF_DEFINED
typedef struct {
    void *value;
    void (*release)(void *);
} VoluteHostRef;
#endif

/* Loads and stores may access fields in unaligned byte storage. */
#define VL_ACCESS(name, type)                                              \
    static inline type vl_get_##name(uintptr_t addr) {                    \
        type result;                                                      \
        memcpy(&result, (const void *)addr, sizeof result);               \
        return result;                                                    \
    }                                                                     \
    static inline void vl_put_##name(uintptr_t addr, type value) {         \
        memcpy((void *)addr, &value, sizeof value);                       \
    }

VL_ACCESS(u8, uint8_t)
VL_ACCESS(u16, uint16_t)
VL_ACCESS(u32, uint32_t)
VL_ACCESS(u64, uint64_t)
VL_ACCESS(f32, float)
VL_ACCESS(f64, double)
VL_ACCESS(word, uintptr_t)
VL_ACCESS(ref, VoluteHostRef)
#undef VL_ACCESS

static inline int32_t vl_i32(uint32_t v) {
    return v <= INT32_MAX ? (int32_t)v : -1 - (int32_t)(UINT32_MAX - v);
}

static inline int64_t vl_i64(uint64_t v) {
    return v <= INT64_MAX ? (int64_t)v : -1 - (int64_t)(UINT64_MAX - v);
}

static inline uint64_t vl_sar(uint64_t v, unsigned n, unsigned width) {
    uint64_t sign = UINT64_C(1) << (width - 1);
    v &= sign + (sign - 1);
    return ((v ^ sign) >> n) - (sign >> n);
}

/* Integer division traps at zero and at signed MIN / -1. MIN % -1 is zero. */
static inline uint64_t vl_div(uint64_t a, uint64_t b, unsigned width,
                              int is_signed, int remainder) {
    uint64_t sign = UINT64_C(1) << (width - 1);
    uint64_t mask = sign + (sign - 1);
    a &= mask;
    b &= mask;
    if (b == 0 || (is_signed && !remainder && a == sign && b == mask))
        abort();
    if (!is_signed)
        return remainder ? a % b : a / b;
    uint64_t x = a & sign ? (-a & mask) : a;
    uint64_t y = b & sign ? (-b & mask) : b;
    uint64_t result = remainder ? x % y : x / y;
    return ((remainder ? a : a ^ b) & sign) ? -result : result;
}

static inline uint64_t vl_trunc_sat(double v, unsigned width, int is_signed) {
    if (isnan(v)) return 0;
    double limit = ldexp(1.0, (int)width - is_signed);
    uint64_t high_bit = UINT64_C(1) << (width - 1);
    if (v >= limit)
        return is_signed ? high_bit - 1 : high_bit + (high_bit - 1);
    if (is_signed)
        return v <= -limit ? -high_bit : (uint64_t)(int64_t)v;
    return v <= 0 ? 0 : (uint64_t)v;
}

static inline void vl_copy(uintptr_t dst, uintptr_t src, uintptr_t n) {
    if (n) memmove((void *)dst, (const void *)src, n);
}

static inline void vl_fill(uintptr_t dst, uint32_t value, uintptr_t n) {
    if (n) memset((void *)dst, (int)value, n);
}

/* Shared tracked aligned heap allocator (defined in volute_runtime.c). */
uintptr_t vl_alloc(uintptr_t size, uintptr_t align, const char *type_name);
void vl_free(uintptr_t ptr);
size_t vl_report_leaks(void);

/* Core host I/O and text helpers (defined in volute_runtime.c). */
void volute_runtime__print_utf8(uint64_t span_ptr);
uint32_t volute_text_eq(uint64_t a_ptr, uint64_t b_ptr);
void volute_text_concat(uintptr_t out, uint64_t a_ptr, uint64_t b_ptr);
void volute_format_i64(uintptr_t out, uint64_t value);
void volute_format_u64(uintptr_t out, uint64_t value);
void volute_format_f32(uintptr_t out, float value);
void volute_format_f64(uintptr_t out, double value);

/* Generated entrypoints when a module exports `main`. */
void volute_run(void);
size_t volute_report_leaks(void);

#endif
