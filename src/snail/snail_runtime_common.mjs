//
// Shared instantiation, linear-memory UTF-8 bridge, and leak reporting
//

/**
 * Instantiate a compiled program, supplying the imports its externs name.
 *
 * @param {BufferSource} bytes
 * @param {(text: string) => void} write
 * @returns {Promise<WebAssembly.Instance>}
 */
export async function instantiate(bytes, write) {
    const { instance } = await WebAssembly.instantiate(bytes, {
        snail_runtime: {
            snail_runtime__print_utf8(spanPtr) {
                write(decodeUtf8(spanPtr, instance.exports));
            },
            snail_runtime__format_int64(retPtr, value) {
                encodeUtf8(retPtr, String(value), instance.exports);
            },
            snail_runtime__format_uint64(retPtr, value) {
                encodeUtf8(retPtr, String(BigInt.asUintN(64, value)), instance.exports);
            },
            snail_runtime__format_float32(retPtr, value) {
                encodeUtf8(retPtr, formatFloat32(value), instance.exports);
            },
            snail_runtime__format_float64(retPtr, value) {
                encodeUtf8(retPtr, String(value), instance.exports);
            },
        },
    });
    return instance;
}

/**
 * Walk the linear-memory heap after `main()` returns and report any live blocks.
 *
 * @param {WebAssembly.Instance} instance
 * @param {(text: string) => void} report
 * @returns {number}
 */
export function reportLeaks(instance, report) {
    const exports = instance.exports;
    const base = exports.snail_heap_base();
    const end = exports.snail_heap_end();
    if (base >= end) {
        return 0;
    }
    const buffer = exports.memory.buffer;
    const view = new DataView(buffer);
    const tableAddr = exports.snail_type_names();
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

// JavaScript numbers are Float64s, so String() would spell a Float32 widened:
// 0.1 as 0.10000000149011612. Instead, take the fewest significant digits that
// round back to the same Float32, at most 9, and spell that number.
function formatFloat32(value) {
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

//
// Direct UTF-8 access over Wasm linear memory
//

const decoder = new TextDecoder("utf-8", { fatal: true });
const encoder = new TextEncoder();

function decodeUtf8(spanPtr, exports) {
    const buffer = exports.memory.buffer;
    const view = new DataView(buffer);
    const dataPtr = view.getUint32(spanPtr, true);
    const length = view.getUint32(spanPtr + 4, true);
    return decoder.decode(new Uint8Array(buffer, dataPtr, length));
}

function encodeUtf8(retPtr, text, exports) {
    const bytes = encoder.encode(text);
    const dataPtr = exports.snail_bytes_new(retPtr, bytes.length);
    new Uint8Array(exports.memory.buffer, dataPtr, bytes.length).set(bytes);
}
