#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"
rev=$(git log -1 --format=%H origin/main -- ../../tree-sitter-volute/src)
toml set extension.toml grammars.volute.rev "$rev" | sponge extension.toml
