"""Built-in type names, operators, target triples, and primitive type rules."""

import math
import platform
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ARCHES",
    "BINARY_TRAITS",
    "BUILTIN_TYPE_NAMES",
    "DEFAULT_CONFIG",
    "FLOATS",
    "INTEGERS",
    "NUMBERS",
    "OSES",
    "SIGNED",
    "UNARY_TRAITS",
    "UNSIGNED",
    "Arch",
    "BinaryOperator",
    "BuildConfig",
    "OptLevel",
    "Os",
    "PrimitiveType",
    "UnaryOperator",
    "binary_result",
    "build_config",
    "can_convert",
    "float_fits",
    "host_arch",
    "host_os",
    "int_bits",
    "limits",
    "literal_fits",
    "unary_result",
]


#
# Public API
#


type PrimitiveType = Literal[
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "USize",
    "Float32",
    "Float64",
    "Bool",
    "Unit",
    "Never",
]

type UnaryOperator = Literal["-", "!", "~"]

type BinaryOperator = Literal[
    "|",
    "^",
    "&",
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "<<",
    ">>",
    "+",
    "-",
    "*",
    "/",
    "%",
]

type Os = Literal["linux", "macos", "windows"]

type Arch = Literal["x86_64", "aarch64"]

type OptLevel = Literal["0", "1", "2", "3", "s", "z"]

OSES: tuple[Os, ...] = ("linux", "macos", "windows")
ARCHES: tuple[Arch, ...] = ("x86_64", "aarch64")

SIGNED: tuple[PrimitiveType, ...] = ("Int8", "Int16", "Int32", "Int64")
UNSIGNED: tuple[PrimitiveType, ...] = ("UInt8", "UInt16", "UInt32", "UInt64", "USize")
INTEGERS: tuple[PrimitiveType, ...] = SIGNED + UNSIGNED
FLOATS: tuple[PrimitiveType, ...] = ("Float32", "Float64")
NUMBERS: tuple[PrimitiveType, ...] = INTEGERS + FLOATS
BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    (*NUMBERS, "Bool", "Unit", "Never", "Self", "Arc", "Span", "Ptr", "Cont")
)

UNARY_TRAITS: Mapping[UnaryOperator, tuple[str, str]] = {
    "-": ("Neg", "neg"),
    "!": ("Not", "not"),
    "~": ("BitNot", "bit_not"),
}

BINARY_TRAITS: Mapping[BinaryOperator, tuple[str, str]] = {
    "==": ("PartialEq", "eq"),
    "!=": ("PartialEq", "ne"),
    "<": ("PartialOrd", "lt"),
    "<=": ("PartialOrd", "le"),
    ">": ("PartialOrd", "gt"),
    ">=": ("PartialOrd", "ge"),
    "+": ("Add", "add"),
    "-": ("Sub", "sub"),
    "*": ("Mul", "mul"),
    "/": ("Div", "div"),
    "%": ("Rem", "rem"),
    "&": ("BitAnd", "bit_and"),
    "|": ("BitOr", "bit_or"),
    "^": ("BitXor", "bit_xor"),
    "<<": ("Shl", "shl"),
    ">>": ("Shr", "shr"),
}


@dataclass(frozen=True)
class BuildConfig:
    os: Os
    arch: Arch
    triple: str

    @property
    def exe_suffix(self) -> str:
        return ".exe" if self.os == "windows" else ""


def build_config(triple: str | None = None) -> BuildConfig:
    if triple is not None:
        return parse_target_triple(triple)
    os_name = host_os()
    arch = host_arch()
    return BuildConfig(
        os=os_name, arch=arch, triple=DEFAULT_TRIPLES[os_name].format(arch=arch)
    )


def host_os() -> Os:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform == "win32":
        return "windows"
    return "linux"


def host_arch() -> Arch:
    machine = platform.machine().lower()
    return "aarch64" if machine in ("aarch64", "arm64") else "x86_64"


DEFAULT_TRIPLES: Mapping[Os, str] = {
    "linux": "{arch}-unknown-linux-gnu",
    "macos": "{arch}-apple-darwin",
    "windows": "{arch}-w64-windows-gnu",
}

DEFAULT_CONFIG = build_config()


def unary_result(operator: UnaryOperator, name: PrimitiveType) -> PrimitiveType | None:
    match operator:
        case "-" if name in FLOATS or name in SIGNED:
            return name
        case "~" if name in INTEGERS:
            return name
        case "!" if name == "Bool":
            return "Bool"
        case _:
            return None


def binary_result(
    operator: BinaryOperator, name: PrimitiveType
) -> PrimitiveType | None:
    """Result type of a primitive binary instruction."""
    if operator in ("==", "!=") and (name in NUMBERS or name == "Bool"):
        return "Bool"
    if operator in ("<", "<=", ">", ">=") and name in NUMBERS:
        return "Bool"
    if operator in ("+", "-", "*", "/") and name in NUMBERS:
        return name
    if operator in ("%", "<<", ">>", "&", "|", "^") and name in INTEGERS:
        return name
    return None


def can_convert(source: PrimitiveType, target: PrimitiveType) -> bool:
    return source == target or (source in NUMBERS and target in NUMBERS)


def literal_fits(value: int, name: PrimitiveType) -> bool:
    low, high = limits(name)
    return low <= value <= high


def limits(name: PrimitiveType) -> tuple[int, int]:
    """The least and greatest values of an integer type."""
    bits = int_bits(name)
    if name in UNSIGNED:
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def int_bits(name: PrimitiveType) -> int:
    return INT_BITS[name]


def float_fits(value: float, name: PrimitiveType) -> bool:
    if name == "Float64":
        return math.isfinite(value)
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return False
    return math.isfinite(rounded)


#
# Target triple parsing and primitive widths
#


INT_BITS: Mapping[PrimitiveType, int] = {
    "Int8": 8,
    "UInt8": 8,
    "Int16": 16,
    "UInt16": 16,
    "Int32": 32,
    "UInt32": 32,
    "Int64": 64,
    "UInt64": 64,
    "USize": 64,
}


def parse_target_triple(triple: str) -> BuildConfig:
    if not triple or any(ch.isspace() for ch in triple):
        raise ValueError(
            f"invalid target triple {triple!r}; expected <arch>-<vendor>-<os>"
        )
    parts = [part.lower() for part in triple.split("-")]
    if not 2 <= len(parts) <= 4 or any(not part for part in parts):
        raise ValueError(
            f"invalid target triple {triple!r}; expected <arch>-<vendor>-<os>"
        )
    arch_part = parts[0]
    if arch_part in ("x86_64", "amd64"):
        arch: Arch = "x86_64"
    elif arch_part in ("aarch64", "arm64"):
        arch = "aarch64"
    else:
        raise ValueError(
            f"unsupported target architecture {parts[0]!r} in {triple!r};"
            " expected x86_64 or aarch64"
        )
    os_candidates = (
        parts[1:2] if len(parts) == 2 else parts[2:3] if len(parts) == 4 else parts[1:3]
    )
    matched_os: set[Os] = set()
    for part in os_candidates:
        if part.startswith("linux"):
            matched_os.add("linux")
        elif part.startswith(("darwin", "macos")):
            matched_os.add("macos")
        elif part.startswith(("windows", "win32", "mingw")):
            matched_os.add("windows")
    if len(matched_os) != 1:
        raise ValueError(
            f"unsupported target OS in {triple!r}; expected linux, macos/darwin, or windows"
        )
    return BuildConfig(os=next(iter(matched_os)), arch=arch, triple="-".join(parts))
