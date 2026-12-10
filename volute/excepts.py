"""Structured user-facing errors; presentation belongs to the CLI."""

from dataclasses import dataclass
from typing import Literal

from .source import Loc

__all__ = [
    "CompilerError",
    "DiagnosticId",
    "InternalError",
    "UserError",
]


#
# Public API
#


class CompilerError(Exception):
    """Base exception for all Volute compiler errors."""


@dataclass
class UserError(CompilerError):
    """A located error, identified by a stable ID that tests and tools match on."""

    loc: Loc
    id: DiagnosticId
    message: str


@dataclass
class InternalError(CompilerError):
    """An internal compiler invariant violation (bug in the compiler)."""

    message: str
    loc: Loc | None = None


#
# Diagnostic IDs
#


type DiagnosticId = Literal[
    "ambiguous-associated-type",
    "ambiguous-method",
    "argument-count",
    "array-too-long",
    "associated-type-cycle",
    "associated-type-in-impl-target",
    "bound-cycle",
    "cannot-infer",
    "duplicate-name",
    "extern-signature",
    "extern-struct-construction",
    "field-mismatch",
    "include-failed",
    "infinite-size",
    "intrinsic-outside-stdlib",
    "invalid-conversion",
    "invalid-entry",
    "invalid-escape",
    "invalid-format",
    "invalid-syntax",
    "literal-out-of-range",
    "missing-annotation",
    "missing-case",
    "missing-field",
    "missing-implementation",
    "missing-method",
    "missing-module",
    "missing-symbol",
    "noa-violation",
    "non-exhaustive-match",
    "not-a-struct",
    "not-a-trait",
    "not-a-trait-method",
    "not-an-associated-type",
    "not-an-array",
    "not-an-enum",
    "not-assignable",
    "not-derivable",
    "orphan-impl",
    "outside-loop",
    "overlapping-impls",
    "override",
    "pattern-mismatch",
    "receiver-mismatch",
    "refutable-pattern",
    "signature-mismatch",
    "specialization-limit",
    "tool-failed",
    "trait-as-type",
    "type-argument-count",
    "type-mismatch",
    "unconstrained-type-parameter",
    "undefined-operator",
    "unreachable-arm",
    "unsatisfied-bound",
]
