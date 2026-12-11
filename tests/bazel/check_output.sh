#!/usr/bin/env bash
set -euo pipefail

BIN="$1"
shift
EXPECTED="$*"
ACTUAL="$("$BIN")"
if [[ "$ACTUAL" != "$EXPECTED" ]]; then
    echo "expected: [$EXPECTED]" >&2
    echo "actual:   [$ACTUAL]" >&2
    exit 1
fi
