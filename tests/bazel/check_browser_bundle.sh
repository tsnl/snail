#!/usr/bin/env bash
set -euo pipefail

EXPECTED="$1"
shift

HTML=""
JS=""
WASM=""
for f in "$@"; do
    case "$f" in
        *.html) HTML="$f" ;;
        *.js)   JS="$f" ;;
        *.wasm) WASM="$f" ;;
    esac
done

test -n "$HTML" && test -s "$HTML"
test -n "$JS" && test -s "$JS"
test -n "$WASM" && test -s "$WASM"

grep -q 'voluteWrite' "$HTML"
grep -q "$(basename "$JS")" "$HTML"

# Verify Wasm magic header (\x00asm).
MAGIC="$(od -An -tx1 -N4 "$WASM" | tr -d ' \n')"
if [[ "$MAGIC" != "0061736d" ]]; then
    echo "unexpected wasm magic: $MAGIC" >&2
    exit 1
fi

# Run the Emscripten bundle under Node if available and verify exact output.
if command -v node >/dev/null 2>&1; then
    ACTUAL="$(node "$JS")"
    if [[ "$ACTUAL" != "$EXPECTED" ]]; then
        echo "expected: [$EXPECTED]" >&2
        echo "actual:   [$ACTUAL]" >&2
        exit 1
    fi
fi
