#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
               FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53,
               "Volute requires 8-bit bytes and IEEE binary32 and binary64");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Volute data uses little-endian byte order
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

typedef struct VlBlock {
    struct VlBlock *prev, *next;
    uintptr_t data, size;
    uint32_t type;
} VlBlock;

static VlBlock *vl_blocks;

static uintptr_t vl_alloc(uintptr_t size, uintptr_t align, uint32_t type) {
    if (align == 0 || (align & (align - 1))) abort();
    if (align < _Alignof(VlBlock *)) align = _Alignof(VlBlock *);
    size_t header = sizeof(VlBlock) + sizeof(VlBlock *);
    if (align - 1 > SIZE_MAX - header || size > SIZE_MAX - header - (align - 1))
        abort();
    VlBlock *block = malloc(header + (align - 1) + size);
    if (block == NULL) abort();
    uintptr_t data = ((uintptr_t)block + header + align - 1) & ~(align - 1);
    memcpy((void *)(data - sizeof block), &block, sizeof block);
    *block = (VlBlock){ .next = vl_blocks, .data = data, .size = size, .type = type };
    if (vl_blocks) vl_blocks->prev = block;
    vl_blocks = block;
    return data;
}

static void vl_free(uintptr_t data) {
    if (!data) return;
    VlBlock *block;
    memcpy(&block, (const void *)(data - sizeof block), sizeof block);
    if (block->prev) block->prev->next = block->next;
    else vl_blocks = block->next;
    if (block->next) block->next->prev = block->prev;
    free(block);
}
