"""How a module's name and its path correspond.

A module is one file, named by its path from a root. The entry's directory is
a program's root, so `import { geo.points { Point } }` reads `geo/points.snail`
beside the entry. The common library is the modules in `src/common`, which come
with the compiler: `import { common.utf8 { valid } }` reads one of them,
whatever is beside the entry. `common.prelude` is the one every module imports
whole without saying so.
"""

from pathlib import Path

from . import ast
from .feedback import UserError

__all__ = ["PRELUDE", "in_library", "module_name", "module_path"]


#
# Public API
#


def module_path(name: str, root: Path) -> Path:
    """Where a module is read from: under the root, or one of the library's
    where the library is."""
    base = LIBRARY.parent if in_library(name) else root
    return base.joinpath(*name.split(".")).with_suffix(".snail")


def module_name(module: ast.Module, root: Path) -> str:
    """The name that `module_path` gives a module's path for."""
    path = module.loc.module.path
    if path.is_relative_to(LIBRARY):
        return dotted(path.relative_to(LIBRARY.parent))
    name = dotted(path.relative_to(root))
    if in_library(name):
        raise UserError(
            module.loc,
            "duplicate-name",
            f"a module cannot be named {name}: `common` and the names under it"
            " are the common library's",
        )
    return name


def in_library(name: str) -> bool:
    """Whether a module's name is one of the library's to give: `common` and
    every name under it."""
    return name.split(".")[0] == LIBRARY.name


#
# Names and paths
#


LIBRARY = Path(__file__).parent.with_name("common")

# The library module that every module imports whole.
PRELUDE = f"{LIBRARY.name}.prelude"


def dotted(path: Path) -> str:
    return ".".join(path.with_suffix("").parts)
