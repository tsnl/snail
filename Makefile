.DEFAULT_GOAL := default

.PHONY: default sync tree-sitter-snail check format wheel zed-grammar-rev

default: sync check

# Builds
#

sync: tree-sitter-snail
	uv sync --all-extras --reinstall-package tree-sitter-snail

tree-sitter-snail:
	cd tree-sitter-snail && tree-sitter generate

# Wheel
#

wheel: sync
	uv build --wheel

# Development
#

test: sync
	uv run --locked pytest tests/

check: sync
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked basedpyright

format:
	uv run --locked ruff format .

# Zed
#

# On a failed git, stop before sponge writes toml's empty output over the file.
zed-grammar-rev:
	rev=$$(git log -1 --format=%H origin/main -- tree-sitter-snail/src) && \
		toml set editors/zed/extension.toml grammars.snail.rev "$$rev" | sponge editors/zed/extension.toml
