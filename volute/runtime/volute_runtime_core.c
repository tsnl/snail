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
