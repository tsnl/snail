"""Find a program's modules: each file is one, named by its path from the root.

The entry file's directory is the root, so `import { geo.points { Point } }`
reads `geo/points.snail` beside it. The common library is the modules in
`src/common`, which come with the compiler: `import { common.utf8 { Utf8 } }`
reads one of them, whatever is beside the entry. `common.prelude` is the one
every module imports whole without saying so.
"""

from functools import cache
from pathlib import Path

from . import ast, source
from .excepts import UserError
from .parser import Parser

__all__ = ["LIBRARY_ROOT", "PRELUDE", "in_library", "library", "load", "module_name"]


#
# Public API
#


def load(entry: Path, parser: Parser) -> tuple[ast.Module, ...]:
    """The entry's module first, then every module its imports reach."""
    root = entry.parent
    loaded: dict[Path, ast.Module] = {}
    pending: list[tuple[Path, ast.Import | None]] = [(entry, None)]
    while pending:
        path, cause = pending.pop(0)
        if path in loaded:
            continue
        loaded[path] = parse(path, parser, cause)
        pending.extend(
            (module_path(i.module, root), i)
            for i in loaded[path].imports
            # The library's modules are part of every program already.
            if not in_library(i.module)
        )
    return tuple(loaded.values())


@cache
def library() -> tuple[ast.Module, ...]:
    """The common library: every module in `src/common`."""
    parser = Parser()
    return tuple(parse(path, parser, None) for path in sorted(LIBRARY.rglob("*.snail")))


def module_name(module: ast.Module, root: Path) -> str:
    """A module is named by its path from a root: the entry's directory, or
    `LIBRARY_ROOT` for a module of the library."""
    return ".".join(module.loc.module.path.relative_to(root).with_suffix("").parts)


def in_library(name: str) -> bool:
    """Whether a module's name is one of the library's to give: `common` and
    every name under it."""
    return name.split(".")[0] == LIBRARY.name


#
# Reading a module
#


LIBRARY = Path(__file__).parent.with_name("common")
LIBRARY_ROOT = LIBRARY.parent

# The library module that every module imports whole.
PRELUDE = f"{LIBRARY.name}.prelude"


def module_path(name: str, root: Path) -> Path:
    return root.joinpath(*name.split(".")).with_suffix(".snail")


def parse(path: Path, parser: Parser, cause: ast.Import | None) -> ast.Module:
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        if cause is None:
            raise
        raise UserError(
            cause.loc, "missing-module", f"no module {cause.module} at {path}"
        ) from None
    return parser.parse(source.Module(path, text))
