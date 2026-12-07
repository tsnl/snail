"""A compiler, and the sessions it takes programs through, stage by stage, from
an entry's path to a bundle."""

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path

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
    vocab,
    wasm,
)
from .feedback import Loc
from .parser import Parser
from .scopes import Context, declare

__all__ = [
    "Compiler",
    "Machine",
    "Session",
    "SessionConfig",
    "default_output_directory",
    "pointer_type",
]


#
# Public API
#


@dataclass(frozen=True)
class Compiler:
    """What is slow to set up, made once and shared by every session."""

    parser: Parser = field(default_factory=Parser)


@dataclass(frozen=True)
class Session:
    """A program and how far it has come. Each stage is made from the one
    before it, once, when something first asks for it."""

    compiler: Compiler
    config: SessionConfig

    def run(self) -> int:
        """Run the bundle, and answer the status it exits with."""
        return dist.execute(self.bundle, self.loc)

    #
    # Stages
    #

    @cached_property
    def bundle(self) -> dist.Bundle:
        return dist.build(self.wat, self.output, self.config.target, self.loc)

    @cached_property
    def wat(self) -> str:
        wat = wasm.emit(self.executable)
        self._write(".wat", wat)
        return wat

    @cached_property
    def executable(self) -> lir.Executable:
        executable = lir_lower.lower(self.context, self.mir, self.config.entry)
        self._write(".lir", lir.format_lir(executable))
        return executable

    @cached_property
    def mir(self) -> mir.Program:
        program = mir_lower.lower(self.context, self.hir)
        self._write(".mir", mir.format_mir(program))
        return program

    @cached_property
    def hir(self) -> hir.Program:
        program = hir_lower.lower(self.context)
        self._write(".hir", hir.format_hir(program))
        return program

    @cached_property
    def context(self) -> Context:
        return declare(self.parsed, self.machine.pointer)

    @cached_property
    def parsed(self) -> tuple[ast.Module, ...]:
        path = self.config.path
        text = path.read_bytes().decode("utf-8")
        parsed = self.compiler.parser.load(feedback.Module(path, text))
        self._write(".ast", ast.format_ast(parsed))
        return parsed

    @cached_property
    def machine(self) -> Machine:
        return Machine.of(self.config)

    #
    # Output files
    #

    @property
    def output(self) -> Path:
        """The path of the program's files, less the suffix each adds. Each
        stage is written as it is made, so a failure leaves those before it."""
        return self.config.output_directory / self.config.entry

    @property
    def loc(self) -> Loc:
        """Where a failure to build or to run is reported: the entry's module."""
        return self.parsed[0].loc

    def _write(self, suffix: str, text: str) -> None:
        path = self.output.with_suffix(suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@dataclass(frozen=True)
class SessionConfig:
    path: Path
    entry: str
    output_directory: Path
    arch: vocab.Arch = "wasm32"
    target: vocab.Target = "nodejs"


@dataclass(frozen=True)
class Machine:
    """The machine a session compiles for, as the passes need it: worked out
    once from the config's arch."""

    pointer: lir.Scalar

    @staticmethod
    def of(config: SessionConfig) -> Machine:
        return Machine(pointer_type(config.arch))


def default_output_directory(path: Path, entry: str) -> Path:
    """A directory of the program's own under build/."""
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return Path("build/snail") / f"{path.stem}-{digest}-{entry}"


def pointer_type(arch: vocab.Arch) -> lir.Scalar:
    match arch:
        case "wasm32":
            return lir.Scalar("i32")
        case "wasm64":
            return lir.Scalar("i64")
