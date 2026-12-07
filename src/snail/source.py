"""Source locations shared by the AST and diagnostics."""

import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Cursor", "Loc", "Module", "Span"]


#
# Public API
#


@dataclass(frozen=True)
class Loc:
    module: Module
    span: Span

    def __repr__(self) -> str:
        """Where the span is, from the working directory, in one-based
        display coordinates: path:line:column-line:column."""
        beg, end = self.span.beg, self.span.end
        path = os.path.relpath(self.module.path)
        return f"{path}:{beg.line + 1}:{beg.column + 1}-{end.line + 1}:{end.column + 1}"

    def as_link(self) -> str:
        """Return path:line:column, using one-based display coordinates."""
        return f"{self.module.path}:{self.span.beg.line + 1}:{self.span.beg.column + 1}"


#
# Location components
#


@dataclass(frozen=True)
class Span:
    """Half-open source interval [beg, end)."""

    beg: Cursor
    end: Cursor


@dataclass(frozen=True)
class Cursor:
    """Zero-based UTF-8 byte offset, line, and byte column."""

    offset: int
    line: int
    column: int


@dataclass(frozen=True)
class Module:
    """A module as it is written: where, and its text."""

    path: Path
    text: str = field(repr=False)
