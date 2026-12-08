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

    def test_the_clauses_come_before_the_items(self) -> None:
        self.assert_formats(
            """
            export { A, B, } import { common.x { Y, Z } common.w { V, } }
            def A := struct {}; def B: i32 = 1;
            """,
            """
            export {
                A,
                B,
            }
            import {
                common.x { Y, Z }
                common.w {
                    V,
                }
            }

            def A := struct {};

            def B: i32 = 1;
            """,
        )

    def test_an_empty_clause_is_dropped(self) -> None:
        self.assert_formats(
            """
            export {} import {}
            def A := struct {};
            """,
            """
            def A := struct {};
            """,
        )

    def test_a_trailing_comma_puts_each_item_on_a_line(self) -> None:
        self.assert_formats(
            """
            def Pair(T: Type,) := struct { first: T, second: T, };
            def Flat(T: Type) := struct {
                first: T,
                second: T
            };
            def Shape := enum { Dot, Box { width: i32, height: i32, } };
            impl Pair(i32) { def sum(self,): i32 = f(self.first, self.second,) + [1, 2][0]; }
            def g(r: { a: i32, }): Fn(i32,) -> i32 = |x: i32,| fmt("{}", [x, r.a,],);
            """,
            """
            def Pair(
                T: Type,
            ) := struct {
                first: T,
                second: T,
            };

            def Flat(T: Type) := struct { first: T, second: T };

            def Shape := enum { Dot, Box {
                width: i32,
                height: i32,
            } };

            impl Pair(i32) {
                def sum(
                    self,
                ): i32 = f(
                    self.first,
                    self.second,
                ) + [1, 2][0];
            }

            def g(r: {
                a: i32,
            }): Fn(
                i32,
            ) -> i32 = |
                x: i32,
            | fmt(
                "{}",
                [
                    x,
                    r.a,
                ],
            );
            """,
        )

    def test_a_trailing_comma_puts_each_case_and_arm_on_a_line(self) -> None:
        self.assert_formats(
            """
            def Color := enum { Red, Green, };
            def Size := enum {
                Small,
                Large
            };
            def f(c: Color): i32 = match (c) {
                Color.Red => 1,
                Color.Green => 2
            };
            def g(c: Color): i32 = match (c) { .Red => 1, _ => match (c) { .Red => 2, _ => 3 }, };
            """,
            """
            def Color := enum {
                Red,
                Green,
            };

            def Size := enum { Small, Large };

            def f(c: Color): i32 = match (c) { Color.Red => 1, Color.Green => 2 };

            def g(c: Color): i32 = match (c) {
                .Red => 1,
                _ => match (c) { .Red => 2, _ => 3 },
            };
            """,
        )

    def test_a_block_with_statements_is_laid_out_over_lines(self) -> None:
        self.assert_formats(
            """
            def f(x: i32): i32 = { let y: i32 = x + 1; let z = { let w = y; w }; f({ z }, |x: i32| { let v = x; v }) };
            def g(): unit = {
                show(1)
            };
            def h(): unit = { show(1); show(2); };
            def i(): unit = { {}; };
            def j(): i32 = { f(1,) };
            """,
            """
            def f(x: i32): i32 = {
                let y: i32 = x + 1;
                let z = {
                    let w = y;
                    w
                };
                f({ z }, |x: i32| {
                    let v = x;
                    v
                })
            };

            def g(): unit = { show(1) };

            def h(): unit = {
                show(1);
                show(2);
            };

            def i(): unit = {
                {};
            };

            def j(): i32 = {
                f(
                    1,
                )
            };
            """,
        )

    def test_an_else_follows_the_brace_before_it(self) -> None:
        self.assert_formats(
            """
            def f(x: i32): i32 = if (x > 2) { x } else if (x > 1) { let y = 1; y } else if (x > 0) { 0 } else { if (c) { 1 } else { 2 } };
            def g(): unit = { if (c) { show(1); }; if (c) { show(2) } else { show(3) }; let v = if (c) { 1 } else { 2 }; f(if (c) { 1 } else { 2 }) };
            def h(): i32 = if (c) {
                1
            };
            """,
            """
            def f(x: i32): i32 = if (x > 2) { x } else if (x > 1) {
                let y = 1;
                y
            } else if (x > 0) { 0 } else { if (c) { 1 } else { 2 } };

            def g(): unit = {
                if (c) {
                    show(1);
                };
                if (c) { show(2) } else { show(3) };
                let v = if (c) { 1 } else { 2 };
                f(if (c) { 1 } else { 2 })
            };

            def h(): i32 = if (c) { 1 };
            """,
        )

    def test_definitions_are_written_as_defs(self) -> None:
        self.assert_formats(
            """
            for[T: Display + PartialEq, n: usize] def f(xs: Arr(T, n)): string = xs[0].display();
            for[T: Type,] impl Box(T): Display { for[U: Type] def keep(self, other: U): U = other; def display(self): string = "box"; }
            def Named := trait: Display + Eq { def name(self): string; def greeting(self): string = self.name(); };
            def Marker := trait {};
            def Empty := struct {};
            def Option(T: Type) := enum { None, Some { value: T } };
            impl Empty {}
            impl &Empty: Marker { extern def now(): i64 from "now"; }
            def tau: f64 = 6.25;
            extern def print(text: string) from "print";
            """,
            """
            for[T: Display + PartialEq, n: usize]
            def f(xs: Arr(T, n)): string = xs[0].display();

            for[
                T: Type,
            ]
            impl Box(T): Display {
                for[U: Type]
                def keep(self, other: U): U = other;

                def display(self): string = "box";
            }

            def Named := trait: Display + Eq {
                def name(self): string;

                def greeting(self): string = self.name();
            };

            def Marker := trait {};

            def Empty := struct {};

            def Option(T: Type) := enum { None, Some { value: T } };

            impl Empty {}

            impl &Empty: Marker {
                extern def now(): i64 from "now";
            }

            def tau: f64 = 6.25;

            extern def print(text: string) from "print";
            """,
        )

    def test_a_comment_is_written_above_its_line(self) -> None:
        self.assert_formats(
            """
            #The module's: a blank line follows it.
            #

            import {
                # points
                geo.points { Point }
                geo.lines { Line } # Trails lines.
            }
            def A := struct {}; # Trails A.
            impl A {
                def f(): i32 = x; # Trails f.

                # g's
                def g(): i32 = {
                    let a = 1; # Trails the let.

                    # The value's.
                    a + h(
                        # In a call: the value's.
                        a,
                    )
                    # Before a closing brace: g's.
                };
            }
            def Shape := enum {
                # Dot's
                Dot,
                Box {
                    # width's
                    width: i32,
                },
            };
            def Pair := struct { first: i32,
                # In a list on one line: the def's.
                second: i32 };
            def area(s: Shape): i32 = match (s) {
                # Dot's arm
                .Dot => 0,
                .Box { width } => {
                    # In a block of one value: the value's.
                    width
                },
            };
            # At the end of the file: the module's.
            """,
            """
            # The module's: a blank line follows it.
            #
            # At the end of the file: the module's.

            import {
                # points
                geo.points { Point }
                # Trails lines.
                geo.lines { Line }
            }

            # Trails A.
            def A := struct {};

            impl A {
                # Trails f.
                def f(): i32 = x;

                # g's
                # Before a closing brace: g's.
                def g(): i32 = {
                    # Trails the let.
                    let a = 1;
                    # The value's.
                    # In a call: the value's.
                    a + h(
                        a,
                    )
                };
            }

            def Shape := enum {
                # Dot's
                Dot,
                Box {
                    # width's
                    width: i32,
                },
            };

            # In a list on one line: the def's.
            def Pair := struct { first: i32, second: i32 };

            def area(s: Shape): i32 = match (s) {
                # Dot's arm
                .Dot => 0,
                .Box { width } => {
                    # In a block of one value: the value's.
                    width
                },
            };
            """,
        )

    def test_a_comment_within_a_line_goes_above_the_line(self) -> None:
        self.assert_formats(
            """
            def f(): i32 = {
                let a = 1;
                if (a) { 1 }
                # Above an `else`: the if's.
                else if (b) { 2 }
                # Above the last `else`: the if's too.
                else { 3 }
            };
            def g(x: bool): i32 =
                if (x) { 1 }
                # Above the `else` of a def's body: the def's.
                else { 2 };
            def h(x: bool): i32 =
                # Below the `=`: the def's.
                match (x) {
                    true => 1,
                    false => 2,
                };
            def k(x: bool): i32 = if (x) {
                1
            } else {
                # In the branch: its value's.
                2
            };
            """,
            """
            def f(): i32 = {
                let a = 1;
                # Above an `else`: the if's.
                # Above the last `else`: the if's too.
                if (a) { 1 } else if (b) { 2 } else { 3 }
            };

            # Above the `else` of a def's body: the def's.
            def g(x: bool): i32 = if (x) { 1 } else { 2 };

            # Below the `=`: the def's.
            def h(x: bool): i32 = match (x) {
                true => 1,
                false => 2,
            };

            def k(x: bool): i32 = if (x) { 1 } else {
                # In the branch: its value's.
                2
            };
            """,
        )

    def test_literals_are_written_as_they_are_read(self) -> None:
        self.assert_formats(
            r"""
            def f(): string = fmt("{{a}} {}\n\"q\" \u{e9}\t\\{}{}{}", 2.5e2, 1e-7, 007, "\0");
            def g(p: { a: i32 }): i32 = match (p) { { a = -1 } => -1, { a = -2.5 } => 0, _ => 0, };
            """,
            r"""
            def f(): string = fmt("{{a}} {}\n\"q\" é\t\\{}{}{}", 250.0, 1e-07, 7, "\0");

            def g(p: { a: i32 }): i32 = match (p) {
                { a = -1 } => -1,
                { a = -2.5 } => 0,
                _ => 0,
            };
            """,
        )

    def test_expressions_and_patterns_are_written_as_they_are_read(self) -> None:
        self.assert_formats(
            """
            def f(o: Option(&Point)): Option(i32) = match (o) {
                .Some { value = Point { x, y = 0 } } => .Some { value = -x },
                Option.Some { value = { x = _ } } => Option(i32).None,
                .None => match (()) { () => .None, },
            };
            def g(s: string): bool = match (s) { "s" => !Span(i32).make(2, || 1)[0].*, true => false };
            """,
            """
            def f(o: Option(&Point)): Option(i32) = match (o) {
                .Some { value = Point { x, y = 0 } } => .Some { value = -x },
                Option.Some { value = { x = _ } } => Option(i32).None,
                .None => match (()) {
                    () => .None,
                },
            };

            def g(s: string): bool = match (s) { "s" => !Span(i32).make(2, || 1)[0].*, true => false };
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
    return f"{declarations}def main(): unit = {body};\n"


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
