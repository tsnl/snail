"""What the compiler tells its user, and where in the source it is about:
locations shared by the AST and diagnostics, the located error the compiler
raises, and the stream they are written to."""

import builtins
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast, get_args

__all__ = [
    "Cursor",
    "DiagnosticId",
    "ErrorId",
    "FeedbackKind",
    "InfoId",
    "Loc",
    "Module",
    "Span",
    "UserError",
    "print",
]


#
# Public API
#


type FeedbackKind = Literal["info", "error"]

type DiagnosticId = ErrorId | InfoId


def print(message: str, *, id: DiagnosticId, loc: Loc | None = None) -> None:
    """Write `path:line:column: kind[id]: message` to stderr, as everything
    said to the user is: stdout carries only what is meant for a program to
    read, such as the path of a bundle. The kind is the id's, and `kind[id]`
    is in the kind's color on a terminal. An id of no kind is a KeyError."""
    kind = KINDS[id]
    where = "" if loc is None else f"{loc.as_link()}: "
    what = f"{kind}[{id}]"
    if in_color():
        what = f"\033[1;{COLORS[kind]}m{what}\033[0m"
    builtins.print(f"{where}{what}: {message}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class UserError(Exception):
    """A located error, identified by a stable ID that tests and tools match on."""

    loc: Loc
    id: ErrorId
    message: str


@dataclass(frozen=True)
class Loc:
    module: Module
    span: Span

    def __repr__(self) -> str:
        """Where the span is, from the working directory:
        path:line:column-line:column."""
        return f"{os.path.relpath(self.module.path)}:{self.span.beg}-{self.span.end}"

    def as_link(self) -> str:
        """path:line:column."""
        return f"{self.module.path}:{self.span.beg}"


#
# Diagnostic IDs: stable names that tests and tools match on, listed by kind
#


# Plain assignments, not `type` statements, so that KINDS can read their ids.
ErrorId = Literal[
    "ambiguous-method",
    "argument-count",
    "array-too-long",
    "bound-cycle",
    "cannot-infer",
    "duplicate-name",
    "extern-signature",
    "field-mismatch",
    "inferred-result",
    "infinite-size",
    "invalid-conversion",
    "invalid-entry",
    "invalid-escape",
    "invalid-format",
    "invalid-syntax",
    "io-failed",
    "literal-out-of-range",
    "missing-annotation",
    "missing-case",
    "missing-field",
    "missing-implementation",
    "missing-method",
    "missing-module",
    "missing-symbol",
    "non-exhaustive-match",
    "not-a-closure",
    "not-a-struct",
    "not-a-trait",
    "not-a-type",
    "not-a-value",
    "not-a-trait-method",
    "not-an-array",
    "not-an-enum",
    "not-constant",
    "not-pod",
    "orphan-impl",
    "overlapping-impls",
    "override",
    "pattern-mismatch",
    "receiver-mismatch",
    "refutable-pattern",
    "signature-mismatch",
    "size-mismatch",
    "specialization-limit",
    "tool-failed",
    "trait-as-type",
    "type-argument-count",
    "type-mismatch",
    "unconstrained-type-parameter",
    "undefined-operator",
    "unreachable-arm",
    "unsatisfied-bound",
    "unused-value",
]

InfoId = Literal["serving-page"]


def ids_of(ids: object) -> tuple[str, ...]:
    return cast(tuple[str, ...], get_args(ids))


KINDS: dict[str, FeedbackKind] = {
    **dict.fromkeys(ids_of(ErrorId), "error"),
    **dict.fromkeys(ids_of(InfoId), "info"),
}


#
# Colors
#

# Bold, in the ANSI color of each kind.
COLORS: dict[FeedbackKind, int] = {"info": 34, "error": 31}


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
    """Zero-based line, and UTF-8 byte column."""

    line: int
    column: int

    def __str__(self) -> str:
        """One-based, as an editor shows it: line:column."""
        return f"{self.line + 1}:{self.column + 1}"


@dataclass(frozen=True)
class Module:
    """A module as it is written: where, and its text."""

    path: Path
    text: str = field(repr=False)
