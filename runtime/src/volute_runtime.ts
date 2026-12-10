//
// Public API: shared runtime contract, WebGPU bindings, linear-memory bridge, and leak reporting
//

declare global {
    namespace WebAssembly {
        // JSPI (JavaScript Promise Integration, Node 24+/26 & modern browsers).
        // Extending Function keeps suspending imports assignable to WebAssembly.Imports.
        class Suspending extends Function {
            constructor(fn: (...args: never[]) => unknown);
        }

        function promising<T extends (...args: never[]) => unknown>(
            fn: T,
        ): (...args: Parameters<T>) => Promise<Awaited<ReturnType<T>>>;
    }
}

export interface ProgramExports extends WebAssembly.Exports {
    memory: WebAssembly.Memory;
    main: () => unknown;
    tick?: (dt: number) => number;
    volute_bytes_new: (retPtr: number, length: number) => number;
    volute_heap_base: () => number;
    volute_heap_end: () => number;
    volute_type_names: () => number;
}

export interface CoreRuntimeBindings {
    // Core linear-memory bridge
    volute_runtime__print_utf8: (spanPtr: number) => void;
    volute_runtime__format_float32: (retPtr: number, value: number) => void;
    volute_runtime__format_float64: (retPtr: number, value: number) => void;
}

export interface WebGpuBindings {
    // WebGPU async (JSPI Suspending)
    webgpu__request_adapter: WebAssembly.Suspending;
    webgpu__adapter_request_device: WebAssembly.Suspending;
    webgpu__buffer_map_async: WebAssembly.Suspending;
    webgpu__queue_on_submitted_work_done: WebAssembly.Suspending;
    webgpu__device_pop_error_scope: WebAssembly.Suspending;

    // GPUDevice
    webgpu__device_get_queue: (device: GPUDevice) => GPUQueue;
    webgpu__device_destroy: (device: GPUDevice) => void;
    webgpu__device_push_error_scope: (device: GPUDevice, filter: number) => void;
    webgpu__device_create_buffer: (
        device: GPUDevice,
        size: number,
        usage: number,
        mappedAtCreation: number,
    ) => GPUBuffer;
    webgpu__device_create_shader_module: (
        device: GPUDevice,
        codeSpanPtr: number,
    ) => GPUShaderModule;
    webgpu__device_create_texture_2d: (
        device: GPUDevice,
        width: number,
        height: number,
        mipLevels: number,
        sampleCount: number,
        formatSpanPtr: number,
        usage: number,
    ) => GPUTexture;
    webgpu__device_create_texture_json: (
        device: GPUDevice,
        descSpanPtr: number,
    ) => GPUTexture;
    webgpu__device_create_sampler_json: (
        device: GPUDevice,
        descSpanPtr: number,
    ) => GPUSampler;
    webgpu__device_create_bind_group_layout_json: (
        device: GPUDevice,
        descSpanPtr: number,
    ) => GPUBindGroupLayout;
    webgpu__device_create_pipeline_layout_one: (
        device: GPUDevice,
        layout: GPUBindGroupLayout,
    ) => GPUPipelineLayout;
    webgpu__device_create_compute_pipeline: (
        device: GPUDevice,
        module: GPUShaderModule,
        entrySpanPtr: number,
    ) => GPUComputePipeline;
    webgpu__device_create_render_pipeline_json: (
        device: GPUDevice,
        module: GPUShaderModule,
        descSpanPtr: number,
    ) => GPURenderPipeline;
    webgpu__device_create_bind_group_buffer: (
        device: GPUDevice,
        layout: GPUBindGroupLayout,
        binding: number,
        buffer: GPUBuffer,
        offset: number,
        size: number,
    ) => GPUBindGroup;
    webgpu__device_create_bind_group_texture_sampler: (
        device: GPUDevice,
        layout: GPUBindGroupLayout,
        textureBinding: number,
        view: GPUTextureView,
        samplerBinding: number,
        sampler: GPUSampler,
    ) => GPUBindGroup;
    webgpu__device_create_command_encoder: (device: GPUDevice) => GPUCommandEncoder;
    webgpu__device_create_render_bundle_encoder_json: (
        device: GPUDevice,
        descSpanPtr: number,
    ) => GPURenderBundleEncoder;
    webgpu__device_create_query_set: (
        device: GPUDevice,
        typeId: number,
        count: number,
    ) => GPUQuerySet;

    // Pipelines
    webgpu__render_pipeline_get_bind_group_layout: (
        pipeline: GPURenderPipeline,
        index: number,
    ) => GPUBindGroupLayout;
    webgpu__compute_pipeline_get_bind_group_layout: (
        pipeline: GPUComputePipeline,
        index: number,
    ) => GPUBindGroupLayout;

    // GPUBuffer
    webgpu__buffer_unmap: (buffer: GPUBuffer) => void;
    webgpu__buffer_destroy: (buffer: GPUBuffer) => void;
    webgpu__buffer_size: (buffer: GPUBuffer) => number;
    webgpu__buffer_usage: (buffer: GPUBuffer) => number;
    webgpu__buffer_read_mapped: (
        buffer: GPUBuffer,
        offset: number,
        size: number,
        dstPtr: number,
    ) => void;
    webgpu__buffer_write_mapped: (
        buffer: GPUBuffer,
        offset: number,
        srcPtr: number,
        size: number,
    ) => void;

    // GPUTexture
    webgpu__texture_create_view: (texture: GPUTexture) => GPUTextureView;
    webgpu__texture_create_view_json: (
        texture: GPUTexture,
        descSpanPtr: number,
    ) => GPUTextureView;
    webgpu__texture_destroy: (texture: GPUTexture) => void;
    webgpu__texture_width: (texture: GPUTexture) => number;
    webgpu__texture_height: (texture: GPUTexture) => number;
    webgpu__texture_depth_or_array_layers: (texture: GPUTexture) => number;

    // GPUCommandEncoder
    webgpu__encoder_begin_render_pass_clear: (
        encoder: GPUCommandEncoder,
        view: GPUTextureView,
        loadOp: number,
        storeOp: number,
        r: number,
        g: number,
        b: number,
        a: number,
    ) => GPURenderPassEncoder;
    webgpu__encoder_begin_render_pass_depth: (
        encoder: GPUCommandEncoder,
        colorView: GPUTextureView,
        depthView: GPUTextureView,
        r: number,
        g: number,
        b: number,
        a: number,
        clearDepth: number,
    ) => GPURenderPassEncoder;
    webgpu__encoder_begin_compute_pass: (
        encoder: GPUCommandEncoder,
    ) => GPUComputePassEncoder;
    webgpu__encoder_copy_buffer_to_buffer: (
        encoder: GPUCommandEncoder,
        source: GPUBuffer,
        sourceOffset: number,
        destination: GPUBuffer,
        destinationOffset: number,
        size: number,
    ) => void;
    webgpu__encoder_clear_buffer: (
        encoder: GPUCommandEncoder,
        buffer: GPUBuffer,
        offset: number,
        size: number,
    ) => void;
    webgpu__encoder_copy_buffer_to_texture: (
        encoder: GPUCommandEncoder,
        source: GPUBuffer,
        offset: number,
        bytesPerRow: number,
        rowsPerImage: number,
        destination: GPUTexture,
        mipLevel: number,
        width: number,
        height: number,
        depthOrArrayLayers: number,
    ) => void;
    webgpu__encoder_copy_texture_to_buffer: (
        encoder: GPUCommandEncoder,
        source: GPUTexture,
        mipLevel: number,
        destination: GPUBuffer,
        offset: number,
        bytesPerRow: number,
        rowsPerImage: number,
        width: number,
        height: number,
        depthOrArrayLayers: number,
    ) => void;
    webgpu__encoder_resolve_query_set: (
        encoder: GPUCommandEncoder,
        querySet: GPUQuerySet,
        firstQuery: number,
        queryCount: number,
        destination: GPUBuffer,
        destinationOffset: number,
    ) => void;
    webgpu__encoder_pop_debug_group: (encoder: GPUCommandEncoder) => void;
    webgpu__encoder_finish: (encoder: GPUCommandEncoder) => GPUCommandBuffer;

    // GPURenderPassEncoder (prototype-bound hot path)
    webgpu__render_pass_set_pipeline: (
        pass: GPURenderPassEncoder,
        pipeline: GPURenderPipeline,
    ) => void;
    webgpu__render_pass_set_bind_group: (
        pass: GPURenderPassEncoder,
        index: number,
        bindGroup: GPUBindGroup,
    ) => void;
    webgpu__render_pass_set_vertex_buffer: (
        pass: GPURenderPassEncoder,
        slot: number,
        buffer: GPUBuffer,
        offset?: number,
        size?: number,
    ) => void;
    webgpu__render_pass_set_index_buffer: (
        pass: GPURenderPassEncoder,
        buffer: GPUBuffer,
        formatId: number,
        offset: number,
        size: number,
    ) => void;
    webgpu__render_pass_draw: (
        pass: GPURenderPassEncoder,
        vertexCount: number,
        instanceCount?: number,
        firstVertex?: number,
        firstInstance?: number,
    ) => void;
    webgpu__render_pass_draw_indexed: (
        pass: GPURenderPassEncoder,
        indexCount: number,
        instanceCount?: number,
        firstIndex?: number,
        baseVertex?: number,
        firstInstance?: number,
    ) => void;
    webgpu__render_pass_draw_indirect: (
        pass: GPURenderPassEncoder,
        indirectBuffer: GPUBuffer,
        indirectOffset: number,
    ) => void;
    webgpu__render_pass_draw_indexed_indirect: (
        pass: GPURenderPassEncoder,
        indirectBuffer: GPUBuffer,
        indirectOffset: number,
    ) => void;
    webgpu__render_pass_set_viewport: (
        pass: GPURenderPassEncoder,
        x: number,
        y: number,
        width: number,
        height: number,
        minDepth: number,
        maxDepth: number,
    ) => void;
    webgpu__render_pass_set_scissor_rect: (
        pass: GPURenderPassEncoder,
        x: number,
        y: number,
        width: number,
        height: number,
    ) => void;
    webgpu__render_pass_set_blend_constant: (
        pass: GPURenderPassEncoder,
        r: number,
        g: number,
        b: number,
        a: number,
    ) => void;
    webgpu__render_pass_set_stencil_reference: (
        pass: GPURenderPassEncoder,
        reference: number,
    ) => void;
    webgpu__render_pass_begin_occlusion_query: (
        pass: GPURenderPassEncoder,
        queryIndex: number,
    ) => void;
    webgpu__render_pass_end_occlusion_query: (pass: GPURenderPassEncoder) => void;
    webgpu__render_pass_pop_debug_group: (pass: GPURenderPassEncoder) => void;
    webgpu__render_pass_end: (pass: GPURenderPassEncoder) => void;

    // GPUComputePassEncoder (prototype-bound hot path)
    webgpu__compute_pass_set_pipeline: (
        pass: GPUComputePassEncoder,
        pipeline: GPUComputePipeline,
    ) => void;
    webgpu__compute_pass_set_bind_group: (
        pass: GPUComputePassEncoder,
        index: number,
        bindGroup: GPUBindGroup,
    ) => void;
    webgpu__compute_pass_dispatch_workgroups: (
        pass: GPUComputePassEncoder,
        workgroupCountX: number,
        workgroupCountY?: number,
        workgroupCountZ?: number,
    ) => void;
    webgpu__compute_pass_dispatch_workgroups_indirect: (
        pass: GPUComputePassEncoder,
        indirectBuffer: GPUBuffer,
        indirectOffset: number,
    ) => void;
    webgpu__compute_pass_pop_debug_group: (pass: GPUComputePassEncoder) => void;
    webgpu__compute_pass_end: (pass: GPUComputePassEncoder) => void;

    // GPURenderBundleEncoder (prototype-bound hot path)
    webgpu__bundle_encoder_set_pipeline: (
        encoder: GPURenderBundleEncoder,
        pipeline: GPURenderPipeline,
    ) => void;
    webgpu__bundle_encoder_set_bind_group: (
        encoder: GPURenderBundleEncoder,
        index: number,
        bindGroup: GPUBindGroup,
    ) => void;
    webgpu__bundle_encoder_set_vertex_buffer: (
        encoder: GPURenderBundleEncoder,
        slot: number,
        buffer: GPUBuffer,
        offset?: number,
        size?: number,
    ) => void;
    webgpu__bundle_encoder_draw: (
        encoder: GPURenderBundleEncoder,
        vertexCount: number,
        instanceCount?: number,
        firstVertex?: number,
        firstInstance?: number,
    ) => void;
    webgpu__bundle_encoder_draw_indexed: (
        encoder: GPURenderBundleEncoder,
        indexCount: number,
        instanceCount?: number,
        firstIndex?: number,
        baseVertex?: number,
        firstInstance?: number,
    ) => void;
    webgpu__bundle_encoder_finish: (encoder: GPURenderBundleEncoder) => GPURenderBundle;

    // GPUQueue
    webgpu__queue_submit_one: (queue: GPUQueue, commandBuffer: GPUCommandBuffer) => void;
    webgpu__queue_write_buffer: (
        queue: GPUQueue,
        buffer: GPUBuffer,
        bufferOffset: number,
        dataPtr: number,
        byteLength: number,
    ) => void;
    webgpu__queue_write_texture: (
        queue: GPUQueue,
        destination: GPUTexture,
        mipLevel: number,
        dataPtr: number,
        byteLength: number,
        bytesPerRow: number,
        rowsPerImage: number,
        width: number,
        height: number,
        depthOrArrayLayers: number,
    ) => void;

    // GPUQuerySet
    webgpu__query_set_destroy: (querySet: GPUQuerySet) => void;
}

export interface DomBindings {
    // DOM tree (prototype-bound)
    dom__node_append_child: (parent: Node, child: Node) => Node;
    dom__node_insert_before: (
        parent: Node,
        child: Node,
        reference: Node | null,
    ) => Node;
    dom__node_remove_child: (parent: Node, child: Node) => Node;
    dom__node_replace_child: (parent: Node, newChild: Node, oldChild: Node) => Node;
    dom__element_remove: (element: Element) => void;

    // DOM creation, lookup, and attributes
    dom__document_body: () => HTMLElement;
    dom__get_element_by_id: (idSpanPtr: number) => Element | null;
    dom__create_element: (tagSpanPtr: number) => Element;
    dom__create_text_node: (textSpanPtr: number) => Text;
    dom__set_attribute: (
        element: Element,
        nameSpanPtr: number,
        valueSpanPtr: number,
    ) => void;
    dom__remove_attribute: (element: Element, nameSpanPtr: number) => void;
    dom__set_text_content: (node: Node, textSpanPtr: number) => void;

    // Canvas and WebGPU presentation
    dom__canvas_set_size: (
        canvas: HTMLCanvasElement,
        width: number,
        height: number,
    ) => void;
    dom__canvas_get_context_webgpu: (
        canvas: HTMLCanvasElement,
    ) => GPUCanvasContext | null;
    dom__context_configure: (
        context: GPUCanvasContext,
        device: GPUDevice,
        formatSpanPtr: number,
        alphaMode: number,
    ) => void;
    dom__context_unconfigure: (context: GPUCanvasContext) => void;
    dom__context_get_current_texture: (context: GPUCanvasContext) => GPUTexture;
    dom__gpu_get_preferred_canvas_format: (retPtr: number) => void;

    // Frame loop (JSPI Suspending)
    dom__next_frame: WebAssembly.Suspending;
}

export interface VoluteRuntimeNamespace
    extends CoreRuntimeBindings,
        WebGpuBindings,
        Record<string, WebAssembly.ImportValue> {}

export interface BrowserRuntimeNamespace
    extends VoluteRuntimeNamespace,
        DomBindings {}

export interface ProgramImports extends WebAssembly.Imports {
    volute_runtime: VoluteRuntimeNamespace;
}

export interface BrowserProgramImports extends ProgramImports {
    volute_runtime: BrowserRuntimeNamespace;
}

export interface RuntimeMemory {
    exports(): ProgramExports;
    decodeUtf8(spanPtr: number): string;
    encodeUtf8(retPtr: number, text: string): void;
    bytes(ptr: number, length: number): Uint8Array<ArrayBuffer>;
}

export interface RuntimeHost {
    imports: ProgramImports;
    bind(exports: ProgramExports): void;
    memory: RuntimeMemory;
}

/**
 * Instantiate a compiled Volute program with an explicit imports object.
 */
export async function instantiate(
    source: BufferSource | WebAssembly.Module,
    imports: ProgramImports,
): Promise<ProgramExports> {
    if (source instanceof WebAssembly.Module) {
        const instance = await WebAssembly.instantiate(source, imports);
        return instance.exports as ProgramExports;
    }
    const { instance } = await WebAssembly.instantiate(source, imports);
    return instance.exports as ProgramExports;
}

/**
 * Run the program entry point under JSPI so suspending host calls work synchronously from Wasm.
 */
export async function runProgram(exports: ProgramExports): Promise<unknown> {
    const main = WebAssembly.promising(exports.main);
    return main();
}

/**
 * Build the shared `volute_runtime` namespace (UTF-8 bridge + WebGPU bindings).
 * Call `bind(exports)` immediately after `instantiate(...)` resolves.
 */
export function createRuntimeHost(
    write: (text: string) => void,
    gpu: GPU,
): RuntimeHost {
    let bound: ProgramExports | undefined;

    const getExports = (): ProgramExports => {
        if (!bound) {
            throw new Error("Volute runtime exports are not bound yet");
        }
        return bound;
    };

    const memory: RuntimeMemory = {
        exports: getExports,
        decodeUtf8: (spanPtr) => decodeUtf8(spanPtr, getExports()),
        encodeUtf8: (retPtr, text) => encodeUtf8(retPtr, text, getExports()),
        bytes: (ptr, length) => new Uint8Array(getExports().memory.buffer, ptr, length),
    };

    const namespace: VoluteRuntimeNamespace = {
        volute_runtime__print_utf8(spanPtr: number) {
            write(memory.decodeUtf8(spanPtr));
        },
        volute_runtime__format_float32(retPtr: number, value: number) {
            memory.encodeUtf8(retPtr, formatFloat32(value));
        },
        volute_runtime__format_float64(retPtr: number, value: number) {
            memory.encodeUtf8(retPtr, String(value));
        },
        ...createWebGpuBindings(gpu, memory),
    };

    return {
        imports: { volute_runtime: namespace },
        bind(exports: ProgramExports) {
            bound = exports;
        },
        memory,
    };
}

/**
 * Walk the linear-memory heap after `main()` returns and report any live blocks.
 */
export function reportLeaks(
    exports: ProgramExports,
    report: (text: string) => void,
): number {
    const base = exports.volute_heap_base();
    const end = exports.volute_heap_end();
    if (base >= end) {
        return 0;
    }
    const buffer = exports.memory.buffer;
    const view = new DataView(buffer);
    const tableAddr = exports.volute_type_names();
    const nameCount = view.getUint32(tableAddr, true);
    let leaks = 0;
    let cursor = base;
    while (cursor < end) {
        const header = view.getUint32(cursor, true);
        const size = header & ~1;
        if (header & 1) {
            const typeId = view.getUint32(cursor + 4, true);
            let typeName = "unknown";
            if (typeId < nameCount) {
                const entry = tableAddr + 4 + typeId * 8;
                const namePtr = view.getUint32(entry, true);
                const nameLen = view.getUint32(entry + 4, true);
                typeName = decoder.decode(new Uint8Array(buffer, namePtr, nameLen));
            }
            const payload = cursor + 8;
            report(
                `leak: ${size} bytes at 0x${payload.toString(16)} (${typeName})\n`,
            );
            leaks += 1;
        }
        cursor += size;
    }
    return leaks;
}

/**
 * Bind a WebIDL prototype method directly with `Function.prototype.call.bind`
 * so Wasm invokes the native binding without an intermediate JS closure.
 */
export function bindMethod<T, Args extends unknown[], R>(
    proto: T,
    name: keyof T & string,
): (self: T, ...args: Args) => R {
    const fn = proto[name];
    if (typeof fn !== "function") {
        throw new Error(`Missing prototype method: ${name}`);
    }
    return Function.prototype.call.bind(fn) as (self: T, ...args: Args) => R;
}

//
// WebGPU bindings
//

const LOAD_OPS: readonly GPULoadOp[] = ["load", "clear"];
const STORE_OPS: readonly GPUStoreOp[] = ["store", "discard"];
const INDEX_FORMATS: readonly GPUIndexFormat[] = ["uint16", "uint32"];
const ERROR_FILTERS: readonly GPUErrorFilter[] = [
    "validation",
    "out-of-memory",
    "internal",
];
const QUERY_TYPES: readonly GPUQueryType[] = ["occlusion", "timestamp"];

function createWebGpuBindings(
    gpu: GPU,
    memory: RuntimeMemory,
): WebGpuBindings {
    return {
        // Async (JSPI)
        webgpu__request_adapter: new WebAssembly.Suspending(() =>
            gpu.requestAdapter(),
        ),
        webgpu__adapter_request_device: new WebAssembly.Suspending(
            (adapter: GPUAdapter) => adapter.requestDevice(),
        ),
        webgpu__buffer_map_async: new WebAssembly.Suspending(
            (buffer: GPUBuffer, mode: number, offset: number, size: number) =>
                buffer.mapAsync(mode, offset, size),
        ),
        webgpu__queue_on_submitted_work_done: new WebAssembly.Suspending(
            (queue: GPUQueue) => queue.onSubmittedWorkDone(),
        ),
        webgpu__device_pop_error_scope: new WebAssembly.Suspending(
            (device: GPUDevice) => device.popErrorScope(),
        ),

        // GPUDevice
        webgpu__device_get_queue: (device) => device.queue,
        webgpu__device_destroy: bindMethod(GPUDevice.prototype, "destroy"),
        webgpu__device_push_error_scope: (device, filter) => {
            device.pushErrorScope(ERROR_FILTERS[filter] ?? "validation");
        },
        webgpu__device_create_buffer: (device, size, usage, mappedAtCreation) =>
            device.createBuffer({
                size,
                usage,
                mappedAtCreation: mappedAtCreation !== 0,
            }),
        webgpu__device_create_shader_module: (device, codeSpanPtr) =>
            device.createShaderModule({ code: memory.decodeUtf8(codeSpanPtr) }),
        webgpu__device_create_texture_2d: (
            device,
            width,
            height,
            mipLevels,
            sampleCount,
            formatSpanPtr,
            usage,
        ) =>
            device.createTexture({
                size: { width, height, depthOrArrayLayers: 1 },
                mipLevelCount: mipLevels,
                sampleCount,
                dimension: "2d",
                format: memory.decodeUtf8(formatSpanPtr) as GPUTextureFormat,
                usage,
            }),
        webgpu__device_create_texture_json: (device, descSpanPtr) =>
            device.createTexture(
                JSON.parse(memory.decodeUtf8(descSpanPtr)) as GPUTextureDescriptor,
            ),
        webgpu__device_create_sampler_json: (device, descSpanPtr) =>
            device.createSampler(
                JSON.parse(memory.decodeUtf8(descSpanPtr)) as GPUSamplerDescriptor,
            ),
        webgpu__device_create_bind_group_layout_json: (device, descSpanPtr) =>
            device.createBindGroupLayout(
                JSON.parse(
                    memory.decodeUtf8(descSpanPtr),
                ) as GPUBindGroupLayoutDescriptor,
            ),
        webgpu__device_create_pipeline_layout_one: (device, layout) =>
            device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        webgpu__device_create_compute_pipeline: (device, module, entrySpanPtr) =>
            device.createComputePipeline({
                layout: "auto",
                compute: { module, entryPoint: memory.decodeUtf8(entrySpanPtr) },
            }),
        webgpu__device_create_render_pipeline_json: (device, module, descSpanPtr) => {
            const desc = JSON.parse(
                memory.decodeUtf8(descSpanPtr),
            ) as GPURenderPipelineDescriptor;
            desc.vertex.module = module;
            if (desc.fragment) {
                desc.fragment.module = module;
            }
            return device.createRenderPipeline(desc);
        },
        webgpu__device_create_bind_group_buffer: (
            device,
            layout,
            binding,
            buffer,
            offset,
            size,
        ) =>
            device.createBindGroup({
                layout,
                entries: [{ binding, resource: { buffer, offset, size } }],
            }),
        webgpu__device_create_bind_group_texture_sampler: (
            device,
            layout,
            textureBinding,
            view,
            samplerBinding,
            sampler,
        ) =>
            device.createBindGroup({
                layout,
                entries: [
                    { binding: textureBinding, resource: view },
                    { binding: samplerBinding, resource: sampler },
                ],
            }),
        webgpu__device_create_command_encoder: bindMethod(
            GPUDevice.prototype,
            "createCommandEncoder",
        ),
        webgpu__device_create_render_bundle_encoder_json: (device, descSpanPtr) =>
            device.createRenderBundleEncoder(
                JSON.parse(
                    memory.decodeUtf8(descSpanPtr),
                ) as GPURenderBundleEncoderDescriptor,
            ),
        webgpu__device_create_query_set: (device, typeId, count) =>
            device.createQuerySet({
                type: QUERY_TYPES[typeId] ?? "occlusion",
                count,
            }),

        // Pipelines
        webgpu__render_pipeline_get_bind_group_layout: bindMethod(
            GPURenderPipeline.prototype,
            "getBindGroupLayout",
        ),
        webgpu__compute_pipeline_get_bind_group_layout: bindMethod(
            GPUComputePipeline.prototype,
            "getBindGroupLayout",
        ),

        // GPUBuffer
        webgpu__buffer_unmap: bindMethod(GPUBuffer.prototype, "unmap"),
        webgpu__buffer_destroy: bindMethod(GPUBuffer.prototype, "destroy"),
        webgpu__buffer_size: (buffer) => buffer.size,
        webgpu__buffer_usage: (buffer) => buffer.usage,
        webgpu__buffer_read_mapped: (buffer, offset, size, dstPtr) => {
            const src = new Uint8Array(buffer.getMappedRange(offset, size));
            memory.bytes(dstPtr, size).set(src);
        },
        webgpu__buffer_write_mapped: (buffer, offset, srcPtr, size) => {
            const dst = new Uint8Array(buffer.getMappedRange(offset, size));
            dst.set(memory.bytes(srcPtr, size));
        },

        // GPUTexture
        webgpu__texture_create_view: bindMethod(GPUTexture.prototype, "createView"),
        webgpu__texture_create_view_json: (texture, descSpanPtr) =>
            texture.createView(
                JSON.parse(memory.decodeUtf8(descSpanPtr)) as GPUTextureViewDescriptor,
            ),
        webgpu__texture_destroy: bindMethod(GPUTexture.prototype, "destroy"),
        webgpu__texture_width: (texture) => texture.width,
        webgpu__texture_height: (texture) => texture.height,
        webgpu__texture_depth_or_array_layers: (texture) =>
            texture.depthOrArrayLayers,

        // GPUCommandEncoder
        webgpu__encoder_begin_render_pass_clear: (
            encoder,
            view,
            loadOp,
            storeOp,
            r,
            g,
            b,
            a,
        ) =>
            encoder.beginRenderPass({
                colorAttachments: [
                    {
                        view,
                        loadOp: LOAD_OPS[loadOp] ?? "clear",
                        storeOp: STORE_OPS[storeOp] ?? "store",
                        clearValue: { r, g, b, a },
                    },
                ],
            }),
        webgpu__encoder_begin_render_pass_depth: (
            encoder,
            colorView,
            depthView,
            r,
            g,
            b,
            a,
            clearDepth,
        ) =>
            encoder.beginRenderPass({
                colorAttachments: [
                    {
                        view: colorView,
                        loadOp: "clear",
                        storeOp: "store",
                        clearValue: { r, g, b, a },
                    },
                ],
                depthStencilAttachment: {
                    view: depthView,
                    depthClearValue: clearDepth,
                    depthLoadOp: "clear",
                    depthStoreOp: "store",
                },
            }),
        webgpu__encoder_begin_compute_pass: bindMethod(
            GPUCommandEncoder.prototype,
            "beginComputePass",
        ),
        webgpu__encoder_copy_buffer_to_buffer: bindMethod(
            GPUCommandEncoder.prototype,
            "copyBufferToBuffer",
        ),
        webgpu__encoder_clear_buffer: bindMethod(
            GPUCommandEncoder.prototype,
            "clearBuffer",
        ),
        webgpu__encoder_copy_buffer_to_texture: (
            encoder,
            source,
            offset,
            bytesPerRow,
            rowsPerImage,
            destination,
            mipLevel,
            width,
            height,
            depthOrArrayLayers,
        ) => {
            encoder.copyBufferToTexture(
                { buffer: source, offset, bytesPerRow, rowsPerImage },
                { texture: destination, mipLevel },
                { width, height, depthOrArrayLayers },
            );
        },
        webgpu__encoder_copy_texture_to_buffer: (
            encoder,
            source,
            mipLevel,
            destination,
            offset,
            bytesPerRow,
            rowsPerImage,
            width,
            height,
            depthOrArrayLayers,
        ) => {
            encoder.copyTextureToBuffer(
                { texture: source, mipLevel },
                { buffer: destination, offset, bytesPerRow, rowsPerImage },
                { width, height, depthOrArrayLayers },
            );
        },
        webgpu__encoder_resolve_query_set: bindMethod(
            GPUCommandEncoder.prototype,
            "resolveQuerySet",
        ),
        webgpu__encoder_pop_debug_group: bindMethod(
            GPUCommandEncoder.prototype,
            "popDebugGroup",
        ),
        webgpu__encoder_finish: bindMethod(GPUCommandEncoder.prototype, "finish"),

        // GPURenderPassEncoder (prototype-bound hot path)
        webgpu__render_pass_set_pipeline: bindMethod(
            GPURenderPassEncoder.prototype,
            "setPipeline",
        ),
        webgpu__render_pass_set_bind_group: bindMethod(
            GPURenderPassEncoder.prototype,
            "setBindGroup",
        ),
        webgpu__render_pass_set_vertex_buffer: bindMethod(
            GPURenderPassEncoder.prototype,
            "setVertexBuffer",
        ),
        webgpu__render_pass_set_index_buffer: (
            pass,
            buffer,
            formatId,
            offset,
            size,
        ) => {
            pass.setIndexBuffer(
                buffer,
                INDEX_FORMATS[formatId] ?? "uint16",
                offset,
                size,
            );
        },
        webgpu__render_pass_draw: bindMethod(GPURenderPassEncoder.prototype, "draw"),
        webgpu__render_pass_draw_indexed: bindMethod(
            GPURenderPassEncoder.prototype,
            "drawIndexed",
        ),
        webgpu__render_pass_draw_indirect: bindMethod(
            GPURenderPassEncoder.prototype,
            "drawIndirect",
        ),
        webgpu__render_pass_draw_indexed_indirect: bindMethod(
            GPURenderPassEncoder.prototype,
            "drawIndexedIndirect",
        ),
        webgpu__render_pass_set_viewport: bindMethod(
            GPURenderPassEncoder.prototype,
            "setViewport",
        ),
        webgpu__render_pass_set_scissor_rect: bindMethod(
            GPURenderPassEncoder.prototype,
            "setScissorRect",
        ),
        webgpu__render_pass_set_blend_constant: (pass, r, g, b, a) => {
            pass.setBlendConstant({ r, g, b, a });
        },
        webgpu__render_pass_set_stencil_reference: bindMethod(
            GPURenderPassEncoder.prototype,
            "setStencilReference",
        ),
        webgpu__render_pass_begin_occlusion_query: bindMethod(
            GPURenderPassEncoder.prototype,
            "beginOcclusionQuery",
        ),
        webgpu__render_pass_end_occlusion_query: bindMethod(
            GPURenderPassEncoder.prototype,
            "endOcclusionQuery",
        ),
        webgpu__render_pass_pop_debug_group: bindMethod(
            GPURenderPassEncoder.prototype,
            "popDebugGroup",
        ),
        webgpu__render_pass_end: bindMethod(GPURenderPassEncoder.prototype, "end"),

        // GPUComputePassEncoder (prototype-bound hot path)
        webgpu__compute_pass_set_pipeline: bindMethod(
            GPUComputePassEncoder.prototype,
            "setPipeline",
        ),
        webgpu__compute_pass_set_bind_group: bindMethod(
            GPUComputePassEncoder.prototype,
            "setBindGroup",
        ),
        webgpu__compute_pass_dispatch_workgroups: bindMethod(
            GPUComputePassEncoder.prototype,
            "dispatchWorkgroups",
        ),
        webgpu__compute_pass_dispatch_workgroups_indirect: bindMethod(
            GPUComputePassEncoder.prototype,
            "dispatchWorkgroupsIndirect",
        ),
        webgpu__compute_pass_pop_debug_group: bindMethod(
            GPUComputePassEncoder.prototype,
            "popDebugGroup",
        ),
        webgpu__compute_pass_end: bindMethod(GPUComputePassEncoder.prototype, "end"),

        // GPURenderBundleEncoder (prototype-bound hot path)
        webgpu__bundle_encoder_set_pipeline: bindMethod(
            GPURenderBundleEncoder.prototype,
            "setPipeline",
        ),
        webgpu__bundle_encoder_set_bind_group: bindMethod(
            GPURenderBundleEncoder.prototype,
            "setBindGroup",
        ),
        webgpu__bundle_encoder_set_vertex_buffer: bindMethod(
            GPURenderBundleEncoder.prototype,
            "setVertexBuffer",
        ),
        webgpu__bundle_encoder_draw: bindMethod(
            GPURenderBundleEncoder.prototype,
            "draw",
        ),
        webgpu__bundle_encoder_draw_indexed: bindMethod(
            GPURenderBundleEncoder.prototype,
            "drawIndexed",
        ),
        webgpu__bundle_encoder_finish: bindMethod(
            GPURenderBundleEncoder.prototype,
            "finish",
        ),

        // GPUQueue
        webgpu__queue_submit_one: (queue, commandBuffer) => {
            queue.submit([commandBuffer]);
        },
        webgpu__queue_write_buffer: (
            queue,
            buffer,
            bufferOffset,
            dataPtr,
            byteLength,
        ) => {
            queue.writeBuffer(buffer, bufferOffset, memory.bytes(dataPtr, byteLength));
        },
        webgpu__queue_write_texture: (
            queue,
            destination,
            mipLevel,
            dataPtr,
            byteLength,
            bytesPerRow,
            rowsPerImage,
            width,
            height,
            depthOrArrayLayers,
        ) => {
            queue.writeTexture(
                { texture: destination, mipLevel },
                memory.bytes(dataPtr, byteLength),
                { bytesPerRow, rowsPerImage },
                { width, height, depthOrArrayLayers },
            );
        },

        // GPUQuerySet
        webgpu__query_set_destroy: bindMethod(GPUQuerySet.prototype, "destroy"),
    };
}

//
// Direct UTF-8 access and shortest Float32 formatting over Wasm linear memory
//

const decoder = new TextDecoder("utf-8", { fatal: true });
const encoder = new TextEncoder();

// JavaScript numbers are Float64s, so String() would spell a Float32 widened:
// 0.1 as 0.10000000149011612. Instead, take the fewest significant digits that
// round back to the same Float32, at most 9, and spell that number.
function formatFloat32(value: number): string {
    if (!Number.isFinite(value)) {
        return String(value);
    }
    for (let digits = 1; digits < 9; digits += 1) {
        const shorter = Number(value.toPrecision(digits));
        if (Math.fround(shorter) === value) {
            return String(shorter);
        }
    }
    return String(Number(value.toPrecision(9)));
}

function decodeUtf8(spanPtr: number, exports: ProgramExports): string {
    const buffer = exports.memory.buffer;
    const view = new DataView(buffer);
    const dataPtr = view.getUint32(spanPtr, true);
    const length = view.getUint32(spanPtr + 4, true);
    return decoder.decode(new Uint8Array(buffer, dataPtr, length));
}

function encodeUtf8(retPtr: number, text: string, exports: ProgramExports): void {
    const bytes = encoder.encode(text);
    const dataPtr = exports.volute_bytes_new(retPtr, bytes.length);
    new Uint8Array(exports.memory.buffer, dataPtr, bytes.length).set(bytes);
}
