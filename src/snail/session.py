"""One program's compilation, stage by stage, from its entry's path to a bundle."""

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from pprint import pformat

from . import ast, dist, lir, lower, source, vocab, wasm
from .parser import Parser
from .scopes import Declarations, declare
from .source import Loc

__all__ = ["Session"]


#
# Public API
#


@dataclass(frozen=True)
class Session:
    """A program and how far it has come. Each stage is made from the one
    before it, once, when something first asks for it."""

    path: Path
    entry: str
    arch: vocab.Arch
    target: vocab.Target
    parser: Parser = field(default_factory=Parser)

    def emit(self, stage: vocab.Emit) -> Path:
        """Write what a stage makes, and answer where it is."""
        match stage:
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
        return dist.build(self.wat, self.output, self.target, self.loc)

    @cached_property
    def wat(self) -> str:
        return wasm.emit(self.executable)

    @cached_property
    def executable(self) -> lir.Executable:
        return lower.lower(self.declarations, self.entry, self.arch)

    @cached_property
    def declarations(self) -> Declarations:
        return declare(self.parsed)

    @cached_property
    def parsed(self) -> tuple[ast.Module, ...]:
        text = self.path.read_bytes().decode("utf-8")
        return self.parser.load(source.Module(self.path, text))

    #
    # Output files
    #

    @property
    def output(self) -> Path:
        """Where a program's files go: a directory of its own under build/."""
        digest = sha256(str(self.path.resolve()).encode("utf-8")).hexdigest()[:8]
        directory = Path("build/snail") / f"{self.path.stem}-{digest}-{self.entry}"
        return directory / self.entry

    @property
    def loc(self) -> Loc:
        """Where a failure to build or to run is reported: the entry's module."""
        return self.parsed[0].loc

    def _write(self, suffix: str, text: str) -> Path:
        path = self.output.with_suffix(suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
