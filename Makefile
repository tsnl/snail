.DEFAULT_GOAL := default

.PHONY: default sync tree-sitter-volute check format wheel test

default: sync check

# Builds
#

sync: tree-sitter-volute
	uv sync --all-extras --reinstall-package tree-sitter-volute

tree-sitter-volute:
	cd tree-sitter-volute && TREE_SITTER_JS_RUNTIME=native tree-sitter generate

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
	uv run --locked python -m basedpyright
	uv run --locked volute format --check examples volute/lib

format:
	uv run --locked ruff format .
	uv run --locked volute format examples volute/lib
