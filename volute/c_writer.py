"""Tiny indentation-aware C emitter with context-managed braced blocks."""

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field

__all__ = ["CWriter", "c_string", "prototype"]


#
# Public API
#


@dataclass
class CWriter:
    lines: list[str] = field(default_factory=list)
    depth: int = 0

    def line(self, text: str = "") -> None:
        self.lines.append(f"{'    ' * self.depth}{text}" if text else "")

    def stmt(self, text: str) -> None:
        self.line(f"{text};")

    def blank(self) -> None:
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def label(self, name: str) -> None:
        self.line(f"{name}: ;")

    @contextmanager
    def block(self, header: str, *, suffix: str = "") -> Generator[None]:
        self.line(f"{header} {{")
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            self.line(f"}}{suffix}")

    @contextmanager
    def else_block(self) -> Generator[None]:
        assert self.lines and self.lines[-1].endswith("}")
        self.lines[-1] = f"{self.lines[-1]} else {{"
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            self.line("}")

    def render(self) -> str:
        return "\n".join(self.lines) + ("\n" if self.lines else "")


def prototype(result: str, name: str, params: Iterable[str]) -> str:
    return f"{result} {name}({', '.join(params) or 'void'})"


def c_string(value: str) -> str:
    return (
        '"'
        + "".join(
            chr(b) if 32 <= b < 127 and b not in (34, 63, 92) else f"\\{b:03o}"
            for b in value.encode()
        )
        + '"'
    )
