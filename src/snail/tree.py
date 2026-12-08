"""A tree of nodes and how it is written out: what the syntax tree and the
trees lowered from it have in common.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import cast

from .feedback import Loc

__all__ = ["Node", "format_tree"]


#
# Public API
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Node:
    """A node of a tree, equal only to itself unless its tree compares nodes
    by their fields, as the lowered trees do."""

    loc: Loc


def format_tree(
    node: Node,
    depth: int,
    lines: list[str],
    spell: Callable[[object], str] = repr,
) -> None:
    """The node on a line of its own, with where it is, and its fields
    indented below it by a tab. A field left at its default is left out, and
    `spell` writes a field that is no node."""
    lines.append("\t" * depth + node_header(node))
    format_fields(node, depth + 1, lines, spell)


#
# Formatting
#


def format_fields(
    node: Node,
    depth: int,
    lines: list[str],
    spell: Callable[[object], str],
) -> None:
    indent = "\t" * depth
    for name, default in written_fields(type(node)):
        value = cast(object, getattr(node, name))
        match value:
            case _ if value == default:
                pass
            case Node():
                lines.append(f"{indent}{name}: {node_header(value)}")
                format_fields(value, depth + 1, lines, spell)
            case tuple() if value and isinstance(value[0], Node):
                lines.append(f"{indent}{name}:")
                for item in cast(tuple[Node, ...], value):
                    format_tree(item, depth + 1, lines, spell)
            case _:
                lines.append(f"{indent}{name}: {spell(value)}")


def node_header(node: Node) -> str:
    return f"{type(node).__name__} {node.loc!r}"


@cache
def written_fields(node_type: type[Node]) -> tuple[tuple[str, object], ...]:
    """A node's fields and their defaults, but its location, which its header
    shows."""
    fields = dataclasses.fields(node_type)
    return tuple((f.name, cast(object, f.default)) for f in fields if f.name != "loc")
