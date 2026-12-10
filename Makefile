.DEFAULT_GOAL := default

.PHONY: default sync tree-sitter-volute runtime check format wheel

default: sync check

# Builds
#

sync: tree-sitter-volute runtime
	uv sync --all-extras --reinstall-package tree-sitter-volute

tree-sitter-volute:
	cd tree-sitter-volute && tree-sitter generate

runtime:
	@test -d runtime/node_modules || npm ci --prefix runtime
	cd runtime && npx tsc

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
	uv run --locked volute format --check

format:
	uv run --locked ruff format .
	uv run --locked volute format
