import dataclasses
import textwrap
import unittest
from pathlib import Path
from typing import cast

import fuzz

from snail import ast, feedback, tree
from snail.formatter import format_module
from snail.parser import Parser

__all__ = ["FormatterTests"]


#
# Tests
#


class FormatterTests(unittest.TestCase):
    def test_every_snail_source_is_formatted(self) -> None:
        for path in SOURCES:
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(format_text(text), text)

    def test_formatting_keeps_what_a_module_says(self) -> None:
        texts = [p.read_text(encoding="utf-8") for p in SOURCES]
        texts.extend(fuzzed_program(seed) for seed in range(8))
        for text in texts:
            module = parse(text)
            formatted = format_module(module)
            self.assertEqual(
                without_locations(parse(formatted)), without_locations(module)
            )
            self.assertEqual(format_text(formatted), formatted)

    def test_a_trailing_comma_puts_each_item_on_a_line(self) -> None:
        self.assert_formats(
            """
            struct Pair<T: Any,> { first: T, second: T, } derive(Eq,)
            struct Flat<T: Any> {
                first: T,
                second: T
            }
            enum Shape = Dot | Box { width: Int32, height: Int32, }
            impl Pair<Int32> = def sum(self,) -> Int32 = f(first, second,) + [1, 2][0]
            """,
            """
            struct Pair<
                T: Any,
            > {
                first: T,
                second: T,
            }
            derive(
                Eq,
            )

            struct Flat<T: Any> { first: T, second: T }

            enum Shape = Dot | Box {
                width: Int32,
                height: Int32,
            }

            impl Pair<Int32> =
                def sum(
                    self,
                ) -> Int32 =
                    f(
                        first,
                        second,
                    ) + [1, 2][0]
            """,
        )

    def test_a_leading_bar_puts_each_case_on_a_line(self) -> None:
        self.assert_formats(
            """
            enum Color = | Red | Green
            enum Size =
            Small
            | Large
            impl A =
                def f(c: Color) -> Int32 = match c with Color.Red -> 1 | Color.Green -> 2
                def g(c: Color) -> Int32 = match c with | Color.Red -> 1 | _ -> (match c with Color.Red -> 2 | _ -> 3)
            """,
            """
            enum Color =
            | Red
            | Green

            enum Size = Small | Large

            impl A =
                def f(c: Color) -> Int32 = match c with Color.Red -> 1 | Color.Green -> 2

                def g(c: Color) -> Int32 =
                    match c with
                    | Color.Red -> 1
                    | _ -> (match c with Color.Red -> 2 | _ -> 3)
            """,
        )

    def test_a_body_is_laid_out_over_lines(self) -> None:
        self.assert_formats(
            """
            impl A =
                def f(x: Int32) -> Int32 = let y = x + 1 in if y > 2 then y else if y > 1 then 1 else let z = (let w = 1 in w) in z
                def g() = if c then a else b
                def h() = show(1); show(2); let x = 3 in show(x)
                def i() = f(if c then a else b, |x: Int32| let y = x in y)
            """,
            """
            impl A =
                def f(x: Int32) -> Int32 =
                    let y = x + 1 in
                    if y > 2 then y
                    else if y > 1 then 1
                    else
                        let z = (let w = 1 in w) in
                        z

                def g() =
                    if c then a
                    else b

                def h() =
                    show(1);
                    show(2);
                    let x = 3 in
                    show(x)

                def i() = f(if c then a else b, |x: Int32| let y = x in y)
            """,
        )

    def test_a_comment_is_written_above_its_line(self) -> None:
        self.assert_formats(
            """
            #The module's: a blank line follows it.
            #

            struct A # Trails A.
            impl A =
                def f() = x # Trails f.

                # g's
                def g() =
                    let a = 1 in # Trails the let.

                    a + h(
                        # In a call: the let's body's.
                        a,
                    )
                # At the end of the file: the module's.
            """,
            """
            # The module's: a blank line follows it.
            #
            # At the end of the file: the module's.

            # Trails A.
            struct A

            impl A =
                # Trails f.
                def f() = x

                # g's
                def g() =
                    # Trails the let.
                    let a = 1 in
                    # In a call: the let's body's.
                    a + h(
                        a,
                    )
            """,
        )

    def test_literals_are_written_as_they_are_read(self) -> None:
        self.assert_formats(
            r"""
            impl A =
                def f() = fmt("{{a}} {}\n\"q\" \u{e9}\t\\", 2.5e2, 1e-7, 007, "\0")
                def g(p: { a: Int32 }) -> Int32 = match p with | { a = -1 } -> -1 | _ -> 0
            """,
            r"""
            impl A =
                def f() = fmt("{{a}} {}\n\"q\" é\t\\", 250.0, 1e-07, 7, "\0")

                def g(p: { a: Int32 }) -> Int32 =
                    match p with
                    | { a = -1 } -> -1
                    | _ -> 0
            """,
        )

    def assert_formats(self, source: str, expected: str) -> None:
        expected = textwrap.dedent(expected).lstrip()
        self.assertEqual(format_text(textwrap.dedent(source).lstrip()), expected)
        self.assertEqual(format_text(expected), expected)


#
# Helpers
#


ROOT = Path(__file__).parent.parent
SOURCES = sorted([*ROOT.glob("examples/*.snail"), *ROOT.glob("src/common/*.snail")])

parser = Parser()


def format_text(text: str) -> str:
    return format_module(parse(text))


def parse(text: str) -> ast.Module:
    return parser.parse(feedback.Module(Path("test.snail"), text))


def fuzzed_program(seed: int) -> str:
    declarations, body, _ = fuzz.program(seed, 20)
    main = "struct Main\nimpl Main =\n    def main() =\n"
    return declarations + main + textwrap.indent(body, "        ")


def without_locations(value: object) -> object:
    """A node as its kind and its fields, but where it is."""
    match value:
        case tree.Node():
            names = (f.name for f in dataclasses.fields(value) if f.name != "loc")
            fields = (cast(object, getattr(value, name)) for name in names)
            return (type(value).__name__, *map(without_locations, fields))
        case tuple():
            return tuple(map(without_locations, cast(tuple[object, ...], value)))
        case _:
            return value
