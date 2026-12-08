import { instantiate as instantiateCommon } from "./snail_runtime_common.mjs";

//
// Browser entry point
//

/**
 * @param {URL} url
 * @returns {Promise<WebAssembly.Instance>}
 */
export async function instantiate(url) {
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(`Cannot load Wasm: ${response.status} ${response.statusText}`);
    }
    return instantiateCommon(await response.arrayBuffer(), write);
}

//
// Browser output
//

function write(text) {
    document.getElementById("output").append(document.createTextNode(text));
}
