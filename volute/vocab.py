"""Built-in type names, operators, architectures, and primitive type rules."""

import math
import platform
import struct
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
    "SIGNED",
    "TARGETS",
    "UNARY_TRAITS",
    "UNSIGNED",
    "WIDTHS",
    "Arch",
    "BinaryOperator",
    "BuildConfig",
    "OptLevel",
    "PrimitiveType",
    "PtrKind",
    "SelfKind",
    "Target",
    "UnaryOperator",
    "binary_result",
    "build_config",
    "can_convert",
    "default_arch",
    "float_fits",
    "host_arch",
    "limits",
    "literal_fits",
    "ptr_bits",
    "ptr_bytes",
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

type PtrKind = Literal["strong", "weak", "raw"]

type SelfKind = Literal["value", "strong", "raw"]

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

type Arch = Literal["x86_64", "aarch64", "wasm32", "wasm64"]

type Target = Literal["native", "browser"]

type OptLevel = Literal["0", "1", "2", "3", "s", "z"]

ARCHES: tuple[Arch, ...] = ("x86_64", "aarch64", "wasm32", "wasm64")
TARGETS: tuple[Target, ...] = ("native", "browser")


def host_arch() -> Arch:
    machine = platform.machine().lower()
    return "aarch64" if machine in ("aarch64", "arm64") else "x86_64"


def default_arch(target: Target) -> Arch:
    return "wasm32" if target == "browser" else host_arch()


@dataclass(frozen=True)
class BuildConfig:
    host: Target
    arch: Arch


def build_config(host: Target = "native", arch: Arch | None = None) -> BuildConfig:
    return BuildConfig(host=host, arch=default_arch(host) if arch is None else arch)


DEFAULT_CONFIG = build_config("native")

SIGNED: tuple[PrimitiveType, ...] = ("Int8", "Int16", "Int32", "Int64")
UNSIGNED: tuple[PrimitiveType, ...] = ("UInt8", "UInt16", "UInt32", "UInt64", "USize")
INTEGERS: tuple[PrimitiveType, ...] = SIGNED + UNSIGNED
FLOATS: tuple[PrimitiveType, ...] = ("Float32", "Float64")
NUMBERS: tuple[PrimitiveType, ...] = INTEGERS + FLOATS
BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    (*NUMBERS, "Bool", "Unit", "Never", "Self")
)

# Integers narrower than the 32-bit Wasm scalar holding them.
WIDTHS: Mapping[PrimitiveType, int] = {
    "Int8": 8,
    "UInt8": 8,
    "Int16": 16,
    "UInt16": 16,
}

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


def ptr_bits(arch: Arch) -> int:
    return 8 * ptr_bytes(arch)


def ptr_bytes(arch: Arch) -> int:
    return 4 if arch == "wasm32" else 8


def limits(name: PrimitiveType, arch: Arch = DEFAULT_CONFIG.arch) -> tuple[int, int]:
    """The least and greatest values of an integer type."""
    if name == "USize":
        bits = ptr_bits(arch)
    else:
        bits = WIDTHS.get(name, 64 if name in ("Int64", "UInt64") else 32)
    if name in UNSIGNED:
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def literal_fits(
    value: int, name: PrimitiveType, arch: Arch = DEFAULT_CONFIG.arch
) -> bool:
    low, high = limits(name, arch)
    return low <= value <= high


def float_fits(value: float, name: PrimitiveType) -> bool:
    if name == "Float64":
        return math.isfinite(value)
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return False
    return math.isfinite(rounded)
