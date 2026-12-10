import { readFile } from "node:fs/promises";
import { stderr, stdout } from "node:process";
import {
    instantiate as instantiateCommon,
    reportLeaks as reportLeaksCommon,
} from "./snail_runtime_common.mjs";

//
// NodeJS entry point
//

/**
 * @param {URL} url
 * @returns {Promise<WebAssembly.Instance>}
 */
export async function instantiate(url) {
    return instantiateCommon(await readFile(url), (text) => {
        stdout.write(text);
    });
}

/**
 * @param {WebAssembly.Instance} instance
 * @returns {number}
 */
export function reportLeaks(instance) {
    return reportLeaksCommon(instance, (text) => {
        stderr.write(text);
    });
}
