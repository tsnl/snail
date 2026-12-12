import dataclasses
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import cast

from volute import ast, source
from volute.formatter import format_source
from volute.parser import Parser

__all__ = ["FormatterTests"]


#
# Tests
#


class FormatterTests(unittest.TestCase):
    def test_every_volute_source_is_formatted_with_standard_comments(self) -> None:
        self.assertTrue(SOURCES)
        for path in SOURCES:
            with self.subTest(path=str(path.relative_to(ROOT))):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(format_text(text), text)
                for line in text.splitlines():
                    stripped = line.lstrip()
                    self.assertFalse(
                        stripped.startswith(("#!", "##")),
                        f"special comment in {path}: {line!r}",
                    )

    def test_formatting_preserves_ast_and_is_idempotent(self) -> None:
        for path in SOURCES:
            with self.subTest(path=str(path.relative_to(ROOT))):
                text = path.read_text(encoding="utf-8")
                parsed = parse(text, path)
                formatted = format_text(text)
                self.assertEqual(
                    without_locations(parse(formatted, path)), without_locations(parsed)
                )
                self.assertEqual(format_text(formatted), formatted)

    def test_magic_trailing_commas_force_line_breaks(self) -> None:
        self.assert_formats(
            """
            export { Pair, Flat, }
            import { prelude.core { Eq, Ord, } prelude.text { Text } }
            derive(Eq,)
            struct Pair<T,> { first: T, second: T, }
            struct Flat<T> {
              first: T,
              second: T
            }
            enum Shape<T,>
              | Dot
              | Box { width: T, height: T, }
            for<T,>
            impl Pair<T,> =
              def sum(self,) -> Int32 = a.f::<Int32,>(first, second,) + [1, 2,][0]
              def take(self, r: Pair<Int32>,) -> Int32 =
                let Pair { first, second, } = r in
                let p = Pair<Int32,> { first = first, second = second, } in
                let c = Shape<Int32>::Box { width = first, height = second, } in
                let msg = fmt("{} {}", first, second,) in
                Pair::make<Int32,>(first, second,)
            """,
            """
            export {
              Pair,
              Flat,
            }

            import {
              prelude.core {
                Eq,
                Ord,
              }
              prelude.text { Text }
            }

            derive(
              Eq,
            )
            struct Pair<
              T,
            > {
              first: T,
              second: T,
            }

            struct Flat<T> { first: T, second: T }

            enum Shape<
              T,
            >
              | Dot
              | Box {
                  width: T,
                  height: T,
                }

            for<
              T,
            >
            impl Pair<
              T,
            > =
              def sum(
                self,
              ) -> Int32 =
                a.f::<
                  Int32,
                >(
                  first,
                  second,
                ) + [
                  1,
                  2,
                ][0]

              def take(
                self,
                r: Pair<Int32>,
              ) -> Int32 =
                let Pair {
                  first,
                  second,
                } = r in
                let p = Pair<
                  Int32,
                > {
                  first = first,
                  second = second,
                } in
                let c = Shape<Int32>::Box {
                  width = first,
                  height = second,
                } in
                let msg = fmt(
                  "{} {}",
                  first,
                  second,
                ) in
                Pair::make<
                  Int32,
                >(
                  first,
                  second,
                )
            """,
        )

    def test_definitions_and_empty_forms(self) -> None:
        self.assert_formats(
            """
            struct extern GpuBuffer
            struct Marker
            trait Tag
            trait Eq: PartialEq + Tag
            impl Marker: Tag
            struct Box<T> { value: T }
              def get(self) noa -> T = self.value
              extern def raw(self) noa -> USize from "raw_ptr"
              intrinsic def trap() noa -> Never from "trap"
            enum Color
              | Red
              | Rgb { r: UInt8, g: UInt8, b: UInt8 }
              def is_red(self) noa -> Bool = match self with Color::Red -> true | _ -> false
            struct Buf<T, n: USize> { data: [n]T }
            struct Grid { cells: [2 + 3]Buf<Int32, 2 * 2> }
            """,
            """
            struct extern GpuBuffer

            struct Marker

            trait Tag

            trait Eq: PartialEq + Tag

            impl Marker: Tag

            struct Box<T> { value: T }
              def get(self) noa -> T = self.value

              extern def raw(self) noa -> USize from "raw_ptr"

              intrinsic def trap() noa -> Never from "trap"

            enum Color
              | Red
              | Rgb { r: UInt8, g: UInt8, b: UInt8 }

              def is_red(self) noa -> Bool =
                match self with
                  | Color::Red -> true
                  | _ -> false

            struct Buf<T, n: USize> { data: [n]T }

            struct Grid { cells: [2 + 3]Buf<Int32, 2 * 2> }
            """,
        )

    def test_blocks_and_control_flow(self) -> None:
        self.assert_formats(
            """
            struct S
              def blocks() -> Int32 =
                let big_value = (let x = 42 in let y = 44 in x + y) in
                let i = big_value in
                if i == 0 then 0 else if i == 1 then 1 else (let z = i * 2 in z)

              def inline_if(x: Int32) -> Int32 = if x > 0 then x else -x

              def match_multiline(x: Option<Int32>) -> Int32 =
                match x with
                  | Option::Some { value, } -> let y = value + 1 in y
                  | Option::None -> 0

              def nested_let_and_seq(x: Option<Int32>) -> Int32 =
                let big_value = let a = 42 in let b = 44 in a + b in
                let matched = match x with | Option::Some { value } -> value | Option::None -> 0 in
                let seq = S::a(); S::b(); big_value + matched in
                # Step one.
                S::a();
                # Step two.
                S::b();
                seq
            """,
            """
            struct S
              def blocks() -> Int32 =
                let big_value =
                ( let x = 42 in
                  let y = 44 in
                  x + y ) in
                let i = big_value in
                if i == 0 then
                  0
                else if i == 1 then
                  1
                else
                ( let z = i * 2 in
                  z )

              def inline_if(x: Int32) -> Int32 = if x > 0 then x else -x

              def match_multiline(x: Option<Int32>) -> Int32 =
                match x with
                  | Option::Some {
                      value,
                    } ->
                    let y = value + 1 in
                    y
                  | Option::None -> 0

              def nested_let_and_seq(x: Option<Int32>) -> Int32 =
                let big_value =
                  let a = 42 in
                  let b = 44 in
                  a + b
                in
                let matched =
                  match x with
                    | Option::Some { value } -> value
                    | Option::None -> 0
                in
                let seq =
                  S::a();
                  S::b();
                  big_value + matched
                in
                # Step one.
                S::a();
                # Step two.
                S::b();
                seq
            """,
        )

    def test_comments_are_preserved_everywhere(self) -> None:
        self.assert_formats(
            """
            #File header line 1.
            #

            # Public exports.
            export { A }

            # Required modules.
            import {
              # Core types.
              prelude.core { Eq }
            }

            # A's comment.
            struct A { # Trails A.
              # The field.
              n: Int32
            }
              def f(self) -> Int32 = self.n # Trails f.

              # g's comment.
              def g(self) -> Int32 =
                # Initialize x.
                let x =
                  # Computed value.
                  self.n in # Trails init.
                let y = x in # Trails let.
                # Run side effect.
                S::tick();
                if x == 0 then
                  # Zero branch.
                  0
                # Non-zero branch.
                else if x == 1 then
                  1
                else
                  2

              def lists() -> Int32 =
                let xs = [
                  # First element.
                  1,
                  # Second element.
                  2,
                ] in
                let r = A {
                  # Field n.
                  n = 1,
                } in
                match xs[0] with
                  # Arm one.
                  | 1 ->
                    # Arm body.
                    r.n
                  | _ -> 0
            # Trailing comment at EOF.
            """,
            """
            # File header line 1.
            #
            # Trailing comment at EOF.

            # Public exports.
            export { A }

            # Required modules.
            import {
              # Core types.
              prelude.core { Eq }
            }

            # A's comment.
            # Trails A.
            struct A {
              # The field.
              n: Int32
            }
              # Trails f.
              def f(self) -> Int32 = self.n

              # g's comment.
              def g(self) -> Int32 =
                # Initialize x.
                let x =
                  # Computed value.
                  # Trails init.
                  self.n
                in
                # Trails let.
                let y = x in
                # Run side effect.
                S::tick();
                if x == 0 then
                  # Zero branch.
                  0
                else
                  # Non-zero branch.
                  if x == 1 then 1 else 2

              def lists() -> Int32 =
                let xs = [
                  # First element.
                  1,
                  # Second element.
                  2,
                ] in
                let r = A {
                  # Field n.
                  n = 1,
                } in
                match xs[0] with
                  # Arm one.
                  | 1 ->
                    # Arm body.
                    r.n
                  | _ -> 0
            """,
        )

    def test_empty_and_comment_only_files(self) -> None:
        self.assertEqual(format_text(""), "")
        self.assertEqual(format_text("   \n\n"), "")
        self.assert_formats(
            "# Just a note.\n# Line two.\n", "# Just a note.\n# Line two.\n"
        )

    def test_literals_and_escapes(self) -> None:
        self.assert_formats(
            r"""
            struct Box { a: Int32 }
              def f() = fmt("{{a}} {} {} {} {}\n\"q\" \u{e9}\t\\", 2.5e2, 1e-7, 007, "\0")
              def g(p: Box) -> Int32 = match p with | Box { a = -1 } -> -1 | _ -> 0
            """,
            r"""
            struct Box { a: Int32 }
              def f() = fmt("{{a}} {} {} {} {}\n\"q\" é\t\\", 250.0, 1e-07, 7, "\0")

              def g(p: Box) -> Int32 =
                match p with
                  | Box { a = -1 } -> -1
                  | _ -> 0
            """,
        )

    def test_cli_format_in_place_check_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "build").mkdir()
            (root / ".hidden").mkdir()
            source_file = root / "src/app.volute"
            source_file.write_text("struct A{x:Int32}\n", encoding="utf-8")
            ignored_build = root / "build/gen.volute"
            ignored_build.write_text("struct B{y:Int32}\n", encoding="utf-8")
            ignored_hidden = root / ".hidden/secret.volute"
            ignored_hidden.write_text("struct C{z:Int32}\n", encoding="utf-8")

            check_fail = run_cli(root, "format", "--check")
            self.assertEqual(check_fail.returncode, 1)
            self.assertEqual(check_fail.stdout.strip(), "src/app.volute")
            self.assertEqual(
                source_file.read_text(encoding="utf-8"), "struct A{x:Int32}\n"
            )

            formatted = run_cli(root, "format")
            self.assertEqual(formatted.returncode, 0, formatted.stderr)
            self.assertEqual(
                source_file.read_text(encoding="utf-8"), "struct A { x: Int32 }\n"
            )
            self.assertEqual(
                ignored_build.read_text(encoding="utf-8"), "struct B{y:Int32}\n"
            )
            self.assertEqual(
                ignored_hidden.read_text(encoding="utf-8"), "struct C{z:Int32}\n"
            )

            check_pass = run_cli(root, "format", "--check")
            self.assertEqual(check_pass.returncode, 0, check_pass.stderr)
            self.assertEqual(check_pass.stdout, "")

            bad = root / "bad.volute"
            bad.write_text("struct A {\n", encoding="utf-8")
            broken = run_cli(root, "format", str(bad))
            self.assertEqual(broken.returncode, 1)
            self.assertIn("invalid-syntax", broken.stderr)

    def test_include_str_formatting(self) -> None:
        self.assert_formats(
            """
            struct Shaders
              def vs() noa -> Text = include_str( "tri.wgsl" )
              def fs() noa -> Text = include_str("frag.wgsl",)
            """,
            """
            struct Shaders
              def vs() noa -> Text = include_str("tri.wgsl")

              def fs() noa -> Text =
                include_str(
                  "frag.wgsl",
                )
            """,
            check_ast=False,
        )

    def test_parameterized_traits_and_defaults_formatting(self) -> None:
        self.assert_formats(
            """
            trait Convert< To > =
              def convert(self) -> To
            trait Combine<Rhs: PartialEq=Self,Out=Self>: Convert<Out> =
              def combine(self, other: Rhs) -> Out
            struct Pair<A,B=A>{a:A,b:B}
            """,
            """
            trait Convert<To> =
              def convert(self) -> To

            trait Combine<Rhs: PartialEq = Self, Out = Self>: Convert<Out> =
              def combine(self, other: Rhs) -> Out

            struct Pair<A, B = A> { a: A, b: B }
            """,
        )

    def test_cfg_attribute_formatting(self) -> None:
        self.assert_formats(
            """
            import {
              cfg(os=macos)
              mac.clock { Clock }
            }
            cfg(os=linux,arch=x86_64)
            derive(PartialEq)
            struct Clock
              extern def now() noa -> Float64 from "perf_now"
            cfg(os=windows)
            impl Clock =
              def tag() -> Int32 = 1
            """,
            """
            import {
              cfg(os = macos)
              mac.clock { Clock }
            }

            cfg(os = linux, arch = x86_64)
            derive(PartialEq)
            struct Clock
              extern def now() noa -> Float64 from "perf_now"

            cfg(os = windows)
            impl Clock =
              def tag() -> Int32 = 1
            """,
        )

    def assert_formats(
        self, raw: str, expected: str, *, check_ast: bool = True
    ) -> None:
        expected = textwrap.dedent(expected).lstrip()
        actual = format_text(textwrap.dedent(raw).lstrip())
        self.assertEqual(actual, expected)
        self.assertEqual(format_text(expected), expected)
        if check_ast:
            self.assertEqual(
                without_locations(parse(actual)), without_locations(parse(expected))
            )


#
# Helpers
#


ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    [*ROOT.glob("examples/*.volute"), *ROOT.glob("volute/lib/**/*.volute")]
)
parser = Parser()


def format_text(text: str) -> str:
    return format_source(
        source.File(Path("test.volute"), text), parser.tree_sitter_parser
    )


def parse(text: str, path: Path = Path("test.volute")) -> ast.File:
    return parser.parse(source.File(path, text))


def run_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "volute.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def without_locations(value: object) -> object:
    """Compare ASTs ignoring source locations."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = (f.name for f in dataclasses.fields(value) if f.name != "loc")
        fields = (cast(object, getattr(value, name)) for name in names)
        return (type(value).__name__, *map(without_locations, fields))
    if isinstance(value, tuple):
        return tuple(map(without_locations, cast(tuple[object, ...], value)))
    return value
