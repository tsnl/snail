import { createHash } from "node:crypto";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { stderr, stdout } from "node:process";
import * as sea from "node:sea";
import {
    createRuntimeHost,
    instantiate as instantiateRuntime,
    reportLeaks as reportLeaksCommon,
    runProgram,
    type ProgramExports,
    type ProgramImports,
} from "./volute_runtime.js";

//
// Public API: NodeJS entry point (regular ESM and Node 26 SEA)
//

export type { ProgramExports, ProgramImports };
export { runProgram };

export async function instantiate(url: URL): Promise<ProgramExports> {
    // WebGPU is intentionally required up front rather than loaded lazily.
    const gpu = await loadWebGpu();
    const bytes = sea.isSea() ? sea.getRawAsset("program.wasm") : await readFile(url);
    const host = createRuntimeHost((text) => {
        stdout.write(text);
    }, gpu);
    const exports = await instantiateRuntime(bytes, host.imports);
    host.bind(exports);
    return exports;
}

export function reportLeaks(exports: ProgramExports): number {
    return reportLeaksCommon(exports, (text) => {
        stderr.write(text);
    });
}

//
// Dawn WebGPU loader (npm `webgpu` or embedded SEA `dawn.node` asset)
//

interface DawnModule {
    create(options: string[]): GPU;
    globals: Record<string, unknown>;
}

let cachedGpu: GPU | undefined;

async function loadWebGpu(): Promise<GPU> {
    if (cachedGpu) {
        return cachedGpu;
    }
    const dawn = sea.isSea() ? await loadSeaDawn() : await loadNpmDawn();
    Object.assign(globalThis, dawn.globals);
    cachedGpu = dawn.create([]);
    return cachedGpu;
}

async function loadNpmDawn(): Promise<DawnModule> {
    const mod = (await import("webgpu")) as unknown as DawnModule;
    return mod;
}

async function loadSeaDawn(): Promise<DawnModule> {
    const raw = new Uint8Array(sea.getRawAsset("dawn.node"));
    const hash = createHash("sha256").update(raw).digest("hex").slice(0, 16);
    const dir = join(tmpdir(), "volute-sea-dawn");
    const addonPath = join(dir, `${hash}-dawn.node`);
    await mkdir(dir, { recursive: true });
    try {
        await stat(addonPath);
    } catch {
        await writeFile(addonPath, raw);
    }
    const mod: { exports: unknown } = { exports: {} };
    process.dlopen(mod, addonPath);
    return mod.exports as DawnModule;
}
