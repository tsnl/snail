import {
    bindMethod,
    createRuntimeHost,
    instantiate as instantiateRuntime,
    reportLeaks as reportLeaksCommon,
    runProgram,
    type BrowserProgramImports,
    type BrowserRuntimeNamespace,
    type DomBindings,
    type ProgramExports,
    type RuntimeMemory,
} from "./volute_runtime.js";

//
// Public API: Browser entry point (WebGPU + minimal DOM / Canvas / RAF)
//

export type { BrowserProgramImports, BrowserRuntimeNamespace, ProgramExports };
export { runProgram };

export async function instantiate(url: URL): Promise<ProgramExports> {
    // WebGPU is intentionally required up front rather than loaded lazily.
    const gpu = navigator.gpu;
    if (!gpu) {
        throw new Error("WebGPU is required (navigator.gpu is unavailable)");
    }
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(
            `Cannot load Wasm: ${response.status} ${response.statusText}`,
        );
    }
    const host = createRuntimeHost(write, gpu);
    const imports: BrowserProgramImports = {
        volute_runtime: {
            ...host.imports.volute_runtime,
            ...createDomBindings(gpu, host.memory),
        },
    };
    const exports = await instantiateRuntime(await response.arrayBuffer(), imports);
    host.bind(exports);
    return exports;
}

export function reportLeaks(exports: ProgramExports): number {
    return reportLeaksCommon(exports, (text) => {
        console.warn(text.trimEnd());
    });
}

//
// Browser DOM, Canvas, and animation-frame bindings
//

const ALPHA_MODES: readonly GPUCanvasAlphaMode[] = ["opaque", "premultiplied"];

function createDomBindings(
    gpu: GPU,
    memory: RuntimeMemory,
): DomBindings {
    return {
        // DOM tree (prototype-bound)
        dom__node_append_child: bindMethod(Node.prototype, "appendChild"),
        dom__node_insert_before: bindMethod(Node.prototype, "insertBefore"),
        dom__node_remove_child: bindMethod(Node.prototype, "removeChild"),
        dom__node_replace_child: bindMethod(Node.prototype, "replaceChild"),
        dom__element_remove: bindMethod(Element.prototype, "remove"),

        // DOM creation, lookup, and attributes
        dom__document_body: () => document.body,
        dom__get_element_by_id: (idSpanPtr) =>
            document.getElementById(memory.decodeUtf8(idSpanPtr)),
        dom__create_element: (tagSpanPtr) =>
            document.createElement(memory.decodeUtf8(tagSpanPtr)),
        dom__create_text_node: (textSpanPtr) =>
            document.createTextNode(memory.decodeUtf8(textSpanPtr)),
        dom__set_attribute: (element, nameSpanPtr, valueSpanPtr) => {
            element.setAttribute(
                memory.decodeUtf8(nameSpanPtr),
                memory.decodeUtf8(valueSpanPtr),
            );
        },
        dom__remove_attribute: (element, nameSpanPtr) => {
            element.removeAttribute(memory.decodeUtf8(nameSpanPtr));
        },
        dom__set_text_content: (node, textSpanPtr) => {
            node.textContent = memory.decodeUtf8(textSpanPtr);
        },

        // Canvas and WebGPU presentation
        dom__canvas_set_size: (canvas, width, height) => {
            canvas.width = width;
            canvas.height = height;
        },
        dom__canvas_get_context_webgpu: (canvas) => canvas.getContext("webgpu"),
        dom__context_configure: (context, device, formatSpanPtr, alphaMode) => {
            context.configure({
                device,
                format: memory.decodeUtf8(formatSpanPtr) as GPUTextureFormat,
                alphaMode: ALPHA_MODES[alphaMode] ?? "premultiplied",
            });
        },
        dom__context_unconfigure: bindMethod(
            GPUCanvasContext.prototype,
            "unconfigure",
        ),
        dom__context_get_current_texture: bindMethod(
            GPUCanvasContext.prototype,
            "getCurrentTexture",
        ),
        dom__gpu_get_preferred_canvas_format: (retPtr) => {
            memory.encodeUtf8(retPtr, gpu.getPreferredCanvasFormat());
        },

        // Frame loop (JSPI)
        dom__next_frame: new WebAssembly.Suspending(
            () => new Promise<number>((resolve) => requestAnimationFrame(resolve)),
        ),
    };
}

//
// Browser output
//

function write(text: string): void {
    const output = document.getElementById("output");
    if (output) {
        output.append(document.createTextNode(text));
    } else {
        console.log(text);
    }
}
