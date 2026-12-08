"""Built-in type names and operators in Snail."""

from typing import Literal

__all__ = [
    "STRING_ESCAPES",
    "Arch",
    "BinaryOperator",
    "PrimitiveType",
    "Target",
    "UnaryOperator",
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
    "Text",
    "Bool",
    "Unit",
]

type UnaryOperator = Literal["+", "-", "!", "~", "&"]

type BinaryOperator = Literal[
    "or",
    "and",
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


type Target = Literal["browser", "nodejs"]

# How wide an address is: wasm32 has 32-bit addresses, wasm64 64-bit ones.
type Arch = Literal["wasm32", "wasm64"]

# What a string's escapes stand for, by what follows the backslash. `\u{1F40C}`
# also stands for the Unicode scalar value in its braces.
STRING_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "\\": "\\", '"': '"'}
