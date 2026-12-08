"""The compiler's driver: each stage of a program in turn, from its path to a
bundle, each written as it is made."""

import shutil
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from . import (
    ast,
    dist,
    feedback,
    hir,
    hir_lower,
    lir,
    lir_lower,
    mir,
    mir_lower,
    wasm,
)
from .parser import Parser
from .scopes import declare

__all__ = [
    "Arch",
    "Config",
    "Stages",
    "build",
    "compile_program",
    "default_output_directory",
    "pointer_type",
]


#
# Public API
#


# How wide an address is: wasm32 has 32-bit addresses, wasm64 64-bit ones. A
# plain assignment, not a `type` statement, so that the command line can read
# its values.
Arch = Literal["wasm32", "wasm64"]


@dataclass(frozen=True)
class Config:
    path: Path
    output_directory: Path
    arch: Arch = "wasm32"

    @property
    def output(self) -> Path:
        """The path of the program's files, less the suffix each adds."""
        return self.output_directory / self.path.stem


@dataclass(frozen=True)
class Stages:
    """What each stage made of a program, as far as its Wasm text."""

    parsed: tuple[ast.Module, ...]
    hir: hir.Program
    mir: mir.Program
    executable: lir.Executable
    wat: str


def build(parser: Parser, config: Config) -> None:
    compile_program(parser, config)
    dist.build(config.output)


def compile_program(parser: Parser, config: Config) -> Stages:
    """Make each stage in turn, and write it to an emptied output directory as
    it is made, so that a failure leaves only the stages before it."""
    empty_directory(config.output_directory)
    text = config.path.read_bytes().decode("utf-8")
    parsed = parser.load(feedback.Module(config.path, text))
    write(config.output, ".ast", ast.format_ast(parsed))
    context = declare(parsed, pointer_type(config.arch))
    hir_program = hir_lower.lower(context)
    write(config.output, ".hir", hir.format_hir(hir_program))
    mir_program = mir_lower.lower(context, hir_program)
    write(config.output, ".mir", mir.format_mir(mir_program))
    executable = lir_lower.lower(context, mir_program)
    write(config.output, ".lir", lir.format_lir(executable))
    wat = wasm.emit(executable)
    write(config.output, ".wat", wat)
    return Stages(parsed, hir_program, mir_program, executable, wat)


def default_output_directory(path: Path) -> Path:
    """A directory of the program's own under build/."""
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return Path("build/snail") / f"{path.stem}-{digest}"


def pointer_type(arch: Arch) -> lir.Scalar:
    match arch:
        case "wasm32":
            return lir.Scalar("i32")
        case "wasm64":
            return lir.Scalar("i64")


#
# Output files
#


def empty_directory(directory: Path) -> None:
    with suppress(FileNotFoundError):
        shutil.rmtree(directory)
    directory.mkdir(parents=True)


def write(output: Path, suffix: str, text: str) -> None:
    dist.output_file(output, suffix).write_text(text, encoding="utf-8")
