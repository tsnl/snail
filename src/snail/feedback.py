"""What the compiler tells its user, and where in the source it is about:
locations shared by the AST and diagnostics, and the stream they are written
to."""

import builtins
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

__all__ = ["Cursor", "FeedbackKind", "Loc", "Module", "Span", "print"]


#
# Public API
#


type FeedbackKind = Literal["note", "info", "warning", "error"]


def print(
    message: str,
    *,
    kind: FeedbackKind,
    loc: Loc | None = None,
    id: str | None = None,
) -> None:
    """Write `path:line:column: kind[id]: message` to stderr, as everything
    said to the user is: stdout carries only what is meant for a program to
    read, such as the path of a bundle. `kind[id]` is in its kind's color on
    a terminal."""
    where = "" if loc is None else f"{loc.as_link()}: "
    what = kind if id is None else f"{kind}[{id}]"
    if in_color():
        what = f"\033[1;{COLORS[kind]}m{what}\033[0m"
    builtins.print(f"{where}{what}: {message}", file=sys.stderr, flush=True)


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
# Colors
#

# Bold, in the ANSI color of each kind.
COLORS: dict[FeedbackKind, int] = {"note": 36, "info": 34, "warning": 33, "error": 31}


def in_color() -> bool:
    """Whether stderr is a terminal, and NO_COLOR (no-color.org) is unset."""
    return sys.stderr.isatty() and not os.environ.get("NO_COLOR")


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
