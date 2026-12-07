"""A compiler, and the sessions it takes programs through, stage by stage, from
an entry's path to a bundle."""

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from pprint import pformat

from . import ast, dist, lir, lower, source, vocab, wasm
from .parser import Parser
from .scopes import Declarations, declare
from .source import Loc

__all__ = ["Compiler", "Session", "SessionConfig", "default_output_directory"]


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

    def emit(self) -> Path:
        """Write what the stage the config names makes, and answer where it is."""
        match self.config.emit:
            case "ast":
                syntax = pformat(self.parsed, sort_dicts=False) + "\n"
                return self._write(".ast", syntax)
            case "lir":
                return self._write(".lir", lir.format_lir(self.executable))
            case "wat":
                return self._write(".wat", self.wat)
            case "bundle":
                return self.bundle.entry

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
        return wasm.emit(self.executable)

    @cached_property
    def executable(self) -> lir.Executable:
        return lower.lower(self.declarations, self.config.entry, self.config.arch)

    @cached_property
    def declarations(self) -> Declarations:
        return declare(self.parsed)

    @cached_property
    def parsed(self) -> tuple[ast.Module, ...]:
        path = self.config.path
        text = path.read_bytes().decode("utf-8")
        return self.compiler.parser.load(source.Module(path, text))

    #
    # Output files
    #

    @property
    def output(self) -> Path:
        """The path of the program's files, less the suffix each adds."""
        return self.config.output_directory / self.config.entry

    @property
    def loc(self) -> Loc:
        """Where a failure to build or to run is reported: the entry's module."""
        return self.parsed[0].loc

    def _write(self, suffix: str, text: str) -> Path:
        path = self.output.with_suffix(suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


@dataclass(frozen=True)
class SessionConfig:
    path: Path
    entry: str
    output_directory: Path
    arch: vocab.Arch = "wasm32"
    target: vocab.Target = "nodejs"
    emit: vocab.Emit = "bundle"


def default_output_directory(path: Path, entry: str) -> Path:
    """A directory of the program's own under build/."""
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return Path("build/snail") / f"{path.stem}-{digest}-{entry}"
