"""Structured user-facing errors; presentation belongs to the CLI."""

from dataclasses import dataclass

from .feedback import ErrorId, Loc

__all__ = ["TypeCheckError", "UserError"]


#
# Public API
#


@dataclass(frozen=True)
class UserError(Exception):
    """A located error, identified by a stable ID that tests and tools match on."""

    loc: Loc
    id: ErrorId
    message: str


class TypeCheckError(UserError):
    pass
