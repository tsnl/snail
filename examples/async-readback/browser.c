#include "Main.h"
#include <emscripten.h>
#include <inttypes.h>
#include <stdio.h>

static void store_pixel(void *dst, uintptr_t value) {
    *(uint32_t *)dst = (uint32_t)value;
}

EMSCRIPTEN_KEEPALIVE void pixel_ready(uintptr_t ticket, int ok, uint32_t value) {
    volute_complete((void *)ticket, ok != 0, value, store_pixel, NULL);
}

EM_JS(void, start_readback, (uintptr_t ticket), {
    (async () => {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw Error("WebGPU adapter unavailable");
        const device = await adapter.requestDevice();
        try {
            const source = device.createBuffer({size: 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
            const buffer = device.createBuffer({size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
            device.queue.writeBuffer(source, 0, new Uint32Array([42]));
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(source, 0, buffer, 0, 4);
            device.queue.submit([encoder.finish()]);
            await buffer.mapAsync(GPUMapMode.READ);
            const pixel = new Uint32Array(buffer.getMappedRange())[0];
            buffer.unmap();
            return pixel;
        } finally {
            device.destroy();
        }
    })().then(value => _pixel_ready(ticket, 1, value),
              () => _pixel_ready(ticket, 0, 0));
});

void read_pixel(VoluteTicket *ticket) {
    start_readback((uintptr_t)ticket);
}

void show_pixel(uint32_t pixel) {
    printf("%" PRIu32 "\n", pixel);
}
