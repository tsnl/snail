"""Built-in type names, operators and string escapes in Snail."""

from typing import Literal, cast, get_args

__all__ = [
    "PRIMITIVE_TYPES",
    "STRING_ESCAPES",
    "BinaryOperator",
    "PrimitiveType",
    "UnaryOperator",
]

#
# Public API
#


# A plain assignment, not a `type` statement, so that PRIMITIVE_TYPES can read
# its names.
PrimitiveType = Literal[
    "i8",
    "i16",
    "i32",
    "i64",
    "u8",
    "u16",
    "u32",
    "u64",
    "usize",
    "f32",
    "f64",
    "string",
    "bool",
    "unit",
]

PRIMITIVE_TYPES = cast(tuple[PrimitiveType, ...], get_args(PrimitiveType))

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


# What a string's escapes stand for, by what follows the backslash. `\u{1F40C}`
# also stands for the Unicode scalar value in its braces.
STRING_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "\\": "\\", '"': '"'}
