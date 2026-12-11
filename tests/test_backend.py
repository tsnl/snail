import math
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from volute import ast, c, dist, mir, parser, source, tir, vocab
from volute.excepts import InternalError, UserError

__all__ = ["BackendTests"]


CC = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
HAS_TOOLS = CC is not None and shutil.which("ninja") is not None

#
# Compiler and integration tests
#


class BackendTests(unittest.TestCase):
    def test_browser_runner(self) -> None:
        loc = parse("struct Main def main() = 0").loc
        bundle = dist.Bundle(
            Path("build/main.c"),
            Path("build/main.h"),
            Path("build/build.ninja"),
            Path("build/main.html"),
        )
        serve = Mock(side_effect=KeyboardInterrupt)
        instance = SimpleNamespace(server_port=12345, serve_forever=serve)
        with (
            patch.object(
                dist, "ThreadingHTTPServer", return_value=nullcontext(instance)
            ) as server,
            patch.object(dist.webbrowser, "open") as open_browser,
            patch("builtins.print"),
        ):
            self.assertEqual(dist.execute(bundle, loc), 0)
            server.assert_called_once()
            open_browser.assert_called_once_with("http://127.0.0.1:12345/main.html")
            serve.assert_called_once()

    def test_opt_flag_and_browser_emcc(self) -> None:
        loc = parse("struct Main def main() = 0").loc
        program = compile_text("struct Main def main() = ()")
        browser32 = compile_text("struct Main def main() = ()", "wasm32")
        browser64 = compile_text("struct Main def main() = ()", "wasm64")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "Main"
            with patch.object(dist.subprocess, "run") as run_mock:
                bundle = dist.build(program, out, "native", emit_only=True)
                run_mock.assert_not_called()
                self.assertEqual(bundle.entry, out.with_suffix(".c"))
                self.assertTrue(bundle.c_source.is_file())
                self.assertTrue(bundle.header.is_file())
                self.assertTrue(bundle.ninja_file.is_file())
            ok = SimpleNamespace(returncode=0, stdout="", stderr="")
            with patch.object(dist.subprocess, "run", return_value=ok) as run_mock:
                native_b = dist.build(program, out, "native", "2", loc, cc="clang")
                cmd = cast(tuple[str, ...], run_mock.call_args.args[0])
                self.assertEqual(cmd, ("ninja", "-C", str(out.parent)))
                ninja = native_b.ninja_file.read_text(encoding="utf-8")
                self.assertIn("cc = clang", ninja)
                self.assertIn("-std=c11", ninja)
                self.assertIn("-O2", ninja)
                self.assertIn("volute_runtime_core.c", ninja)
                self.assertIn("volute_runtime_native.c", ninja)
                self.assertIn("-lm", ninja)
            with patch.object(dist.subprocess, "run", return_value=ok) as run_mock:
                b32 = dist.build(browser32, out, "browser", "s", loc, cc="emcc")
                cmd = cast(tuple[str, ...], run_mock.call_args.args[0])
                self.assertEqual(cmd, ("ninja", "-C", str(out.parent)))
                ninja = b32.ninja_file.read_text(encoding="utf-8")
                self.assertIn("cc = emcc", ninja)
                self.assertIn("-Os", ninja)
                self.assertIn("-sJSPI=1", ninja)
                self.assertNotIn("-sMEMORY64=1", ninja)
                self.assertIn("volute_runtime_browser.c", ninja)
                self.assertIn("Main.js | Main.wasm", ninja)
                self.assertEqual(b32.entry, out.with_suffix(".html"))
                self.assertIn('<script src="Main.js"></script>', b32.entry.read_text())
            with patch.object(dist.subprocess, "run", return_value=ok) as run_mock:
                b64 = dist.build(browser64, out, "browser", "z", loc, cc="emcc")
                ninja = b64.ninja_file.read_text(encoding="utf-8")
                self.assertIn("-Oz", ninja)
                self.assertIn("-sMEMORY64=1", ninja)
            with (
                patch.object(
                    dist.subprocess, "run", side_effect=FileNotFoundError("no ninja")
                ),
                self.assertRaises(UserError) as raised,
            ):
                dist.build(program, out, "native", "s", loc, cc="clang")
            self.assertEqual(raised.exception.id, "tool-failed")
            bad = SimpleNamespace(returncode=1, stdout="", stderr="compile error")
            with (
                patch.object(dist.subprocess, "run", return_value=bad),
                self.assertRaises(UserError) as raised,
            ):
                dist.build(program, out, "native", "1", loc, cc="clang")
            self.assertEqual(raised.exception.id, "tool-failed")
            self.assertIn("compile error", raised.exception.message)

    def test_static_calls_and_extern_signatures(self) -> None:
        file = parse(
            'struct Print extern def print_utf8(text: []UInt8) from "print" struct Main def main() = Print::print_utf8("hello".utf8())'
        )
        print_struct, print_impl, main_struct, main_impl = file.definitions
        assert isinstance(print_struct, ast.Struct)
        assert isinstance(print_impl, ast.Impl)
        assert isinstance(main_struct, ast.Struct)
        assert isinstance(main_impl, ast.Impl)
        self.assertEqual(print_impl.defs[0].link_name, "print")
        self.assertIsNone(print_impl.defs[0].body)
        self.assertIsInstance(main_impl.defs[0].body, ast.StaticMethodCallExpr)
        src = c.emit(
            mir.lower(
                tir.elaborate(parser.Parser().program_from_file("main", file), "Main")
            )
        ).source
        self.assertIn("void print(", src)
        # Fields stay in braces, and a trait declares no imports.
        for text in (
            'struct A { extern def f() from "f" }',
            'struct A { intrinsic def f() from "f" }',
            'trait T = extern def f() from "f"',
            'trait T = intrinsic def f() from "f"',
            'struct A extern def f(x) from "f"',
            'struct A extern f(x: Int32) from "f"',
            'struct A intrinsic f(x: Int32) from "f"',
            "struct A def f() = A.field",
            "extern Print = print(text: Text)",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse(text)
        # The host supplies one function for an import, not one per type.
        for text in (
            'struct A extern def f<T>(x: T) from "f"',
            'struct A<T> { x: T } extern def f() from "f"',
            'struct A extern def f<T>(x: T) from "volute_intrinsic__id"',
        ):
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(text + " struct Main def main() = ()")
            self.assertEqual(raised.exception.id, "extern-signature")
        # `intrinsic def` is reserved for stdlib (`prelude` and `std`) modules.
        for text in (
            'struct A intrinsic def f() noa -> USize from "heap_base"',
            'struct A intrinsic def f<T>() noa -> USize from "size_of"',
        ):
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(text + " struct Main def main() = ()")
            self.assertEqual(raised.exception.id, "intrinsic-outside-stdlib")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_an_extern_def_is_a_method(self) -> None:
        # It may take `self`, sit beside defined methods, and satisfy a trait.
        declarations = textwrap.dedent("""\
            trait Sink =
              def write(self, text: Text)
              def line(self, text: Text) = self.write(fmt("{}\\n", text))
            struct Console { tag: Int32 }
            impl Console: Sink =
              extern def write(self, text: Text) from "volute_runtime__write_to"
            struct Null
            impl Null: Sink =
              extern def write(self, text: Text) from "volute_runtime__print_utf8"
            struct G
              def twice<S: Sink>(sink: S, text: Text) = sink.line(text); sink.line(text)
            """)
        text = main_program('G::twice(Null {}, "to a trait")', declarations)
        self.assertEqual(run(text), "to a trait\nto a trait\n")
        # `self` is handed to the host first, unless it has no size.
        src = c.emit(
            compile_text(main_program('Console { tag = 1 }.line("x")', declarations))
        ).source
        self.assertIn("volute_runtime__write_to", src)
        self.assertIn("main_Console_as_main_Sink_write", src)
        failures = {
            # An extern def is held to the trait's signature like any method.
            'trait Tr =\n    def f(self) -> Int32\nstruct S\nimpl S: Tr =\n    extern def f(self) -> Text from "f"': "signature-mismatch",
            'trait Tr =\n    def f(self) -> Int32 = 1\nstruct S\nimpl S: Tr =\n    extern def f(self) -> Int32 from "f"': "override",
        }
        for extra, id_ in failures.items():
            with self.subTest(extra=extra):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program('Print::print("x")', extra))
                self.assertEqual(raised.exception.id, id_)

    def test_only_reachable_specializations_are_lowered(self) -> None:
        src = c.emit(
            compile_text(
                textwrap.dedent("""\
                struct Main
                  def main() -> Int32 = Identity::id(1) + Identity::id(2)
                  def unused() -> Text = Identity::id("never lowered")
                struct Identity
                  def id<T>(value: T) -> T = value
                """)
            )
        ).source
        self.assertIn("volute_main", src)
        self.assertIn("main_Identity_id_Int32", src)
        self.assertNotIn("unused", src)
        self.assertNotIn("never lowered", src)

    def test_rule_diagnostics(self) -> None:
        cases = (
            (
                "struct Main def main(self) = ()",
                "invalid-entry",
            ),
            (
                "struct Main def main(x: Int32) = ()",
                "invalid-entry",
            ),
            (
                "struct Main<T> { value: T } def main() = ()",
                "invalid-entry",
            ),
            (
                "struct Main def main() = 1.5 & 2.5",
                "unsatisfied-bound",
            ),
            (
                "struct Main def main() = -true",
                "unsatisfied-bound",
            ),
            (
                'struct Main def main() = "a" + "b"',
                "unsatisfied-bound",
            ),
            (
                "struct Main def main() = Int32(true)",
                "invalid-conversion",
            ),
            (
                "struct Main def main() = var x: UInt8 = 256; ()",
                "literal-out-of-range",
            ),
            (
                "struct Main def main() = var x = [1].span(); var y = x[Int32(0)]; ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = []",
                "missing-annotation",
            ),
            (
                "struct Main def main() = var x = if true then 1 else false; ()",
                "type-mismatch",
            ),
            (
                "trait I = def f(self) -> Int32 def g(self) -> Int32 = 1 "
                "struct S impl S: I = def f(self) -> Int32 = 2 def g(self) -> Int32 = 3",
                "override",
            ),
            (
                "trait I = def f(self) -> Int32 struct S impl S: I",
                "missing-implementation",
            ),
            (
                "trait I = def f(self) -> Int32 struct S impl S: I = def h(self) = ()",
                "not-a-trait-method",
            ),
            ("struct S impl S: Int32", "not-a-trait"),
            (
                "struct Main def main() = var a: []Int32 = [1, 2]; ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = var b = [1] == [1]; ()",
                "unsatisfied-bound",
            ),
            # Bounds hold wherever a type is written, used or not.
            (
                "trait Shape = def area(self) -> Int32 struct Inner<U: Shape> { u: U } struct Box<T> { inner: Inner<T> }",
                "unsatisfied-bound",
            ),
            (
                "trait Shape = def area(self) -> Int32 struct Inner<U: Shape> { u: U } enum E<T> | A { value: Inner<T> }",
                "unsatisfied-bound",
            ),
            (
                "trait Shape = def area(self) -> Int32 struct Inner<U: Shape> { u: U } struct S def f(x: Inner<Int32>) = ()",
                "unsatisfied-bound",
            ),
            (
                "trait Shape = def area(self) -> Int32 trait Tr struct Inner<U: Shape> { u: U } for<T> impl Inner<T>: Tr",
                "unsatisfied-bound",
            ),
            (
                "trait Shape = def area(self) -> Int32 struct Inner<U: Shape> { u: U } trait K = def f(self) -> Inner<Bool>",
                "unsatisfied-bound",
            ),
            ("derive(Show) struct S", "not-derivable"),
            (
                "struct S struct Main def main() = var b = S {} == S {}; ()",
                "unsatisfied-bound",
            ),
            (
                "struct Main def same<T>(a: T, b: T) -> Bool = a == b "
                "def main() = var b = Main::same(1, 1); ()",
                "unsatisfied-bound",
            ),
            (
                "derive(Eq) struct S struct Main def main() = var b = S {} == S {}; ()",
                "unsatisfied-bound",
            ),
            ("trait E: Missing", "missing-symbol"),
            (
                "trait P = def p(self) -> Int32 trait E: P struct S impl S: E "
                "struct Main def g<T: E>(x: T) = () def main() = Main::g(S {})",
                "unsatisfied-bound",
            ),
            (
                "trait A = def a(self) -> Int32 trait B = def b(self) -> Int32 for<T: B> impl T: A = def a(self) -> Int32 = self.b() for<T: A> impl T: B = def b(self) -> Int32 = self.a() struct Main def main() = var x = 1.a(); ()",
                "bound-cycle",
            ),
            (
                "struct Main def main() = var a: [2]Int32 = [1, 2, 3]; ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = var a = [1].span(); var b: [1]Int32 = a; ()",
                "type-mismatch",
            ),
            (
                "trait Tr struct S for<T> impl S: Tr",
                "unconstrained-type-parameter",
            ),
            ("struct S<T: Int32> { x: T }", "not-a-trait"),
            (
                "trait I = def f(self) -> Int32 struct S impl S: I = def f(self) = () "
                "struct Main def main() = var x = S {}.f(); ()",
                "signature-mismatch",
            ),
            (
                "trait I = def f(self) -> Int32 struct S "
                "impl S: I = def f(self) -> Int32 = 1 for<T> impl T: I = def f(self) -> Int32 = 2 "
                "struct Main def main() = var x = S {}.f(); ()",
                "overlapping-impls",
            ),
            (
                # Overlapping blanket impls are rejected at declaration time.
                "trait A trait B trait I = def f(self) -> Int32 struct S "
                "impl S: A impl S: B "
                "for<T: A> impl T: I = def f(self) -> Int32 = 1 for<T: B> impl T: I = def f(self) -> Int32 = 2 "
                "struct Main def main() = var x = S {}.f(); ()",
                "overlapping-impls",
            ),
            (
                # Partial overlap between generic impls is rejected via symmetric unification.
                "trait Tr = def f(self) -> Int32 struct Pair<A, B> { a: A, b: B } "
                "for<T> impl Pair<T, Int32>: Tr = def f(self) -> Int32 = 1 "
                "for<U> impl Pair<Int32, U>: Tr = def f(self) -> Int32 = 2 "
                "struct Main def main() = ()",
                "overlapping-impls",
            ),
            (
                # Array whose byte size overflows 32-bit linear memory is rejected.
                "struct Main def main() = var a: Option<[1152921504606846976]Int64> = Option::None; ()",
                "array-too-long",
            ),
            (
                "trait I = def f(self) -> Int32 struct S struct Main "
                "def g<T: I>(x: T) = () def main() = Main::g(S {})",
                "unsatisfied-bound",
            ),
            (
                "trait I = def f(self) -> Int32 struct S struct B<T: I> { x: T } "
                "struct Main def main() = var b = B { x = S {} }; ()",
                "unsatisfied-bound",
            ),
            (
                "trait I = def f(self) -> Int32 struct S "
                "struct Main def main() = var i: I = S {}; ()",
                "trait-as-type",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def f(c: C) -> Int32 = match c with | C::A -> 1 "
                "def main() = var x = Main::f(C::A); ()",
                "non-exhaustive-match",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def f(c: C) -> Int32 = match c with | C::A -> 1 | C::B { value = 0 } -> 2 "
                "def main() = var x = Main::f(C::A); ()",
                "non-exhaustive-match",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = var x = C::D; ()",
                "missing-case",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = var x = C::B; ()",
                "field-mismatch",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = var x = C::A == C::A; ()",
                "unsatisfied-bound",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = match 1 with | C::A -> () | _ -> ()",
                "pattern-mismatch",
            ),
            (
                "enum L<T> | E | N { value: T } struct Main def main() = var x = L::E; ()",
                "cannot-infer",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = var C::A = C::A; ()",
                "refutable-pattern",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = var P { a = 1 } = P { a = 2 }; ()",
                "refutable-pattern",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = var P { a } = 1; ()",
                "pattern-mismatch",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = var P { z } = P { a = 1 }; ()",
                "missing-field",
            ),
            # A type parameter is opaque: it has its bounds' methods alone.
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T: I>(v: T) -> Int32 = v.x def main() = var y = Main::g(S { x = 1 }); ()",
                "missing-field",
            ),
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T: I>(v: T) -> Int32 = v def main() = var y = Main::g(S { x = 1 }); ()",
                "type-mismatch",
            ),
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T>(v: T) -> Int32 = v.f() def main() = var y = Main::g(S { x = 1 }); ()",
                "missing-method",
            ),
            (
                "struct Box<T> { value: T } def make<U>() -> Int32 = 1 "
                "struct Main def main() = var b = Box<Int32>::make(); ()",
                "cannot-infer",
            ),
            (
                "struct Box<T> { value: T } "
                "struct Main def grow<T>(x: T) = Main::grow(Box { value = x }) "
                "def main() = Main::grow(1)",
                "specialization-limit",
            ),
            (
                "struct P { x: Int32, y: Int32 } "
                "struct Main def main() = var P { x, x } = P { x = 1, y = 2 }; ()",
                "duplicate-name",
            ),
            (
                "trait Shape = def area(self) -> Int32 "
                "struct Box<T: Shape> { x: T } def tag() -> Int32 = 1 "
                "struct Main def main() -> Int32 = Box<Int32>::tag()",
                "unsatisfied-bound",
            ),
        )
        for text, id_ in cases:
            with self.subTest(text=text):
                with self.assertRaises(UserError) as raised:
                    compile_text(text)
                self.assertEqual(raised.exception.id, id_)
        # Struct construction propagates inferred type parameters left-to-right.
        compile_text(
            "enum List<T> | Nil | Cons { head: T, tail: &List<T> } "
            "struct Pair<T> { left: T, right: List<T> } "
            "struct Main def main() = var p = Pair { left = 1, right = List::Nil }; ()"
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_numeric_control_flow_and_recursion(self) -> None:
        cases = (
            (
                "struct Main def main() -> Int32 = 2 + 3 * 4",
                "14",
            ),
            (
                "struct Main def main() -> Int32 = var x = 1; (var x = 2; x) + x",
                "3",
            ),
            (
                "struct Main def main() -> Int32 = var x = 1; (if false then (var x = 2; x) else x) + x",
                "2",
            ),
            (
                "struct Main def main() -> Int32 = if !(1.5 > 2.0) then 1 else 0",
                "1",
            ),
            (
                "struct Main def main() -> Int32 = if false then 7 else if true then 9 else 11",
                "9",
            ),
            (
                "struct Main def main() -> Int32 = if false and (1 / 0 == 0) then 7 else 9",
                "9",
            ),
            (
                "struct Main def main() -> Int32 = if true or (1 / 0 == 0) then 7 else 9",
                "7",
            ),
            (
                "struct Main def fib(n: Int32) -> Int32 = if n <= 1 then n else Main::fib(n - 1) + Main::fib(n - 2) def main() -> Int32 = Main::fib(10)",
                "55",
            ),
            (
                "struct Main def main() -> Int32 = var x = if true then 4 else 5; x * 2",
                "8",
            ),
            (
                "struct Main def main() -> Int32 = Int32(UInt8(300))",
                "44",
            ),
            (
                "struct Main def main() -> Int32 = var x: USize = 3; Int32(x * 2 - 1)",
                "5",
            ),
            (
                "struct Main def main() -> Int32 = var b: UInt8 = 200; Int32(b + 100)",
                "44",
            ),
            (
                "struct Main def main() -> Int32 = if 2 == USize(2) then 1 else 0",
                "1",
            ),
            (
                "struct Main def main() -> Int32 = Int32(Int8(200))",
                "-56",
            ),
            (
                "struct Main def main() -> Int32 = Int32(Float64(7) / 2.0)",
                "3",
            ),
            (
                "struct Main def main() -> Int32 = Int32(Int64(1) << Int64(40) >> Int64(38))",
                "4",
            ),
            # A loop goes round in constant stack, however many times.
            (
                "struct Main def main() -> Int32 = var n = 0; while n < 1000000 do (n = n + 1); n",
                "1000000",
            ),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(execute(compile_text(text)), expected)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_zero_size_types_are_erased(self) -> None:
        program = textwrap.dedent("""\
            struct Marker
            struct Wrapped { marker: Marker, nothing: Unit }
            struct Mixed { a: Unit, b: Int32, c: Marker, d: Int32 }
              def sum(self) -> Int32 = self.b + self.d
            enum Maybe<T> | None | Some { value: T }
            struct Main
              def id<T>(x: T) -> T = x
              def count(xs: []Unit) -> Int32 = Int32(xs.len())
              def payload(m: Maybe<Unit>) -> Int32 =
                match m with
                  | Maybe::Some { value = () } -> 7
                  | Maybe::None -> 0
              def main() -> Int32 =
                var u = ();
                var w = Wrapped { marker = Marker {}, nothing = Main::id(u) };
                var m = Mixed { d = 4, c = w.marker, b = 3, a = w.nothing };
                var units: [3]Unit = [(), (), ()];
                var none: [0]Int32 = [];
                m.sum() * 1000 + Main::count(units.span()) * 100 + Main::payload(Maybe::Some { value = () }) * 10 + Int32(none.len())
            """)
        compiled = compile_text(program)
        self.assertEqual(execute(compiled), "7370")
        src = c.emit(compiled).source
        self.assertNotIn("main_Wrapped", src)
        self.assertNotIn("main_Marker", src)
        self.assertIn("main_Mixed", src)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_assignment(self) -> None:
        declarations = textwrap.dedent("""\
            struct Point { x: Int32, y: Int32 }
              def shift(&self, by: Int32) = self.x = self.x + by
            struct Line { start: Point, end: Point }
            struct Holder { unit: Unit, count: Int32 }
            struct Counter
              def twice(n: Int32) -> Int32 =
                n = n * 2;
                n
            """)
        cases = {
            "var n = 1; n = n + 1; n = n * 10; show(n)": "20\n",
            "show(Counter::twice(21))": "42\n",
            # Structs are value types; `&p` shares through ARC and `&self` mutates in place.
            'var p = Point { x = 1, y = 2 }; var copy = p; copy.y = 99; var q = &p; q.y = 9; var _ = p.shift(3); show(fmt("{} {} {}", p.x, p.y, copy.y))': "4 9 99\n",
            "var l = Line { start = Point { x = 0, y = 0 }, end = Point { x = 1, y = 1 } }; l.end.x = 5; show(l.end.x)": "5\n",
            # A span writes to the array it views.
            'var a = [1, 2, 3]; a[0] = 10; var s = a.span(); s[1] = 20; var t = s.subspan(1, 2); t[1] = 30; show(fmt("{} {} {}", a[0], a[1], a[2]))': "10 20 30\n",
            # Bytes are packed, and stored as such.
            "var b: [2]UInt8 = [1, 2]; b[1] = 255; show(b[1])": "255\n",
            # A value of size zero is not stored, but the code that makes it runs.
            "var h = Holder { unit = (), count = 1 }; h.unit = (); var u = (); u = (); var units = [(), ()]; units[1] = (); show(h.count)": "1\n",
            # An assignment answers Unit wherever a value may stand.
            "var n = 0; var m = 1; var _ = if n == 0 then n = 5 else m = 5; show(n * 10 + m)": "51\n",
            "var n = 0; var _ = match n with | 0 -> (n = 7) | _ -> (); show(n)": "7\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        # An index is checked when it writes, as when it reads: a span's
        # against its own count.
        for body in (
            "var a = [1, 2]; a[2] = 0",
            "var s = [1, 2, 3].span().subspan(0, 2); s[2] = 0",
            "var none: [0]Int32 = []; none[0] = 1",
            "var units = [(), ()]; units[2] = ()",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body, declarations))
        failures = {
            "3 = 4": "not-assignable",
            "1 + 1 = 2": "not-assignable",
            "var a = 1; var b = 2; a = b = 3": "not-assignable",
            "Counter::twice(1) = 2": "not-assignable",
            "var p = Point { x = 1, y = 2 }; p.z = 1": "missing-field",
            "var n = 1; n = true": "type-mismatch",
            "m = 1": "missing-symbol",
            'var t = "a"; t[0] = 1': "unsatisfied-bound",
            "var a = [1]; a[true] = 1": "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)
        # Fields are always accessed and set through `self`, never by bare name.
        for bad in (
            "struct P { x: Int32 } def reset(self) = x = 0",
            "struct P { x: Int32 } def get(self) -> Int32 = x",
        ):
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                compile_text(main_program("()", bad))
            self.assertEqual(raised.exception.id, "missing-symbol")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_loops(self) -> None:
        declarations = textwrap.dedent("""\
            struct Spin
              def forever() -> Never = loop ()
            """)
        cases = {
            # `while` tests its condition before each round, the first too.
            "var n = 0; var i = 0; while i < 4 do (n = n + i; i = i + 1); show(n)": "6\n",
            "var n = 1; while false do (n = 2); show(n)": "1\n",
            # `continue` goes round again, and a `while` tests its condition first.
            "var n = 0; var i = 0; while i < 10 do (i = i + 1; if i % 2 == 0 then continue else n = n + i); show(n)": "25\n",
            # `loop` goes round until a `break`, which leaves the innermost loop.
            "var i = 0; loop (i = i + 1; if i == 5 then break else ()); show(i)": "5\n",
            "var pairs = 0; var i = 0; while i < 3 do (var j = 0; loop (if j == i then break else (pairs = pairs + 1; j = j + 1)); i = i + 1); show(pairs)": "3\n",
            # A loop answers Unit wherever a value may stand.
            "var n = 0; var _ = if n == 0 then loop (n = 1; break) else (); show(n)": "1\n",
            "var n = 3; var _ = match n with | 3 -> while n > 0 do (n = n - 1) | _ -> (); show(n)": "0\n",
            # `break` and `continue` are Never, which stands for any type.
            "var total = 0; var i = 0; loop (var x = if i < 3 then i * 10 else break; total = total + x; i = i + 1); show(total)": "30\n",
            "var xs = [1, 2, 3]; var i: USize = 0; var total = 0; loop (var v = match i with | 3 -> break | _ -> xs[i]; total = total + v; i = i + 1); show(total)": "6\n",
            "var n = 0; var i = 0; while i < 5 do (i = i + 1; var odd = if i % 2 == 0 then continue else i; n = n + odd); show(n)": "9\n",
            "var i = 0; loop (i = i + 1; if i < 3 then continue else break); show(i)": "3\n",
            # A `loop` that no `break` leaves is Never, and so is a call to a
            # method that answers it.
            "var x: Int32 = if false then Spin::forever() else 5; show(x)": "5\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        failures = {
            "break": "outside-loop",
            "continue": "outside-loop",
            "while 1 do ()": "type-mismatch",
            "loop (1)": "type-mismatch",
            "var n: Never = 1; ()": "type-mismatch",
            # A `loop` that a `break` leaves answers Unit.
            "var n: Never = loop (break); ()": "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_equality_and_derive(self) -> None:
        program = textwrap.dedent("""\
            derive(PartialEq, Eq)
            struct Point
            { x: Int32
            , y: Int32 }

            derive(PartialEq)
            enum Shape
              | Circle { center: Point, radius: Float64 }
              | Square { corner: Point, side: Int32 }
              | Empty

            derive(PartialEq, Eq)
            enum List<T>
              | Nil
              | Cons { head: T, tail: &List<T> }

            derive(PartialEq, Eq)
            struct Pair<A, B>
            { left: A
            , right: B }

            struct Main
              def same<T: PartialEq>(a: T, b: T) -> Bool = a == b
              def bit(b: Bool, place: Int32) -> Int32 = if b then place else 0
              def main() -> Int32 =
                var p = Point { x = 1, y = 2 };
                var l = List::Cons { head = 1, tail = &List::Cons { head = 2, tail = &List<Int32>::Nil } };
                Main::bit(p == Point { y = 2, x = 1 }, 1)
                  + Main::bit(p != Point { x = 1, y = 3 }, 2)
                  + Main::bit(Shape::Circle { center = p, radius = 1.5 } == Shape::Circle { radius = 1.5, center = p }, 4)
                  + Main::bit(Shape::Circle { center = p, radius = 1.5 } == Shape::Square { corner = p, side = 1 }, 8)
                  + Main::bit(l == List::Cons { head = 1, tail = &List::Cons { head = 2, tail = &List::Nil } }, 16)
                  + Main::bit(l == List::Cons { head = 1, tail = &List::Nil }, 32)
                  + Main::bit("héllo" == "héllo", 64)
                  + Main::bit("a" != "b", 128)
                  + Main::bit([1, 2, 3].span() == [1, 2, 3].span(), 256)
                  + Main::bit(Main::same(Pair { left = p, right = "x" }, Pair { left = p, right = "x" }), 512)
                  + Main::bit(() == (), 1024)
                  + Main::bit(Shape::Empty == Shape::Empty, 2048)
            """)
        # Each comparison that holds sets its bit; the 8 and 32 ones must not.
        self.assertEqual(execute(compile_text(program)), "4055")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_span_index_is_checked(self) -> None:
        program = "struct Main def main() -> Int32 = var a = [1].span(); a[1]"
        with self.assertRaises(subprocess.CalledProcessError):
            execute(compile_text(program))

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_subspans(self) -> None:
        prefix = "struct Main def main() -> Int32 = var a = [1, 2, 3, 4, 5].span(); "
        cases = (
            (
                "var b = a.subspan(1, 3); b[0] * 100 + b[2] * 10 + Int32(b.len())",
                "243",
            ),
            ("var b = a.subspan(1, 3).subspan(2, 1); b[0]", "4"),
            ("Int32(a.subspan(5, 0).len())", "0"),
            ("var b = a.subspan(0, 5); if b == a then 1 else 0", "1"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                self.assertEqual(execute(compile_text(prefix + main)), expected)
        for main in ("a.subspan(1, 3)[3]", "a.subspan(6, 0)[0]", "a.subspan(2, 4)[0]"):
            with (
                self.subTest(main=main),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                execute(compile_text(prefix + main))

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_records_arrays_and_specializations(self) -> None:
        cases = (
            (
                "struct Main def main() -> Int32 = [4, 8][1]",
                "8",
            ),
            (
                "struct Main def first(xs: []Int32) -> Int32 = xs[0] def main() -> Int32 = var a = [4, 8, 15].span(); a[2] + Int32(a.len())",
                "18",
            ),
            (
                "struct Main def first(xs: []Int32) -> Int32 = xs[0] def main() -> Int32 = Int32([4, 8].len())",
                "2",
            ),
            (
                "struct Main def first(xs: []Int32) -> Int32 = xs[0] def main() -> Int32 = Main::first([7, 9].span())",
                "7",
            ),
            (
                "struct Main def first(xs: []Int32) -> Int32 = xs[0] def main() -> Int32 = var a: [0]Int32 = []; Int32(a.len())",
                "0",
            ),
            (
                'struct Main def first(xs: []Int32) -> Int32 = xs[0] def main() -> Int32 = Int32("héllo".utf8().len())',
                "6",
            ),
            (
                "struct Box<T> { value: T } def get(self) -> T = self.value def copy(self, value: T) -> Box<T> = Box<T> {value=value} struct Main def main() -> Int32 = Box {value=1}.copy(2).get()",
                "2",
            ),
            (
                "struct Identity def id<T>(x: T) -> T = x struct Main def main() -> Int32 = var first = Identity::id(4); if Identity::id(true) then first else 0",
                "4",
            ),
            (
                "struct Pair { left: Int32, right: Int32 } def sum(self) -> Int32 = self.left + self.right struct Main def main() -> Int32 = Pair {right=4, left=3}.sum()",
                "7",
            ),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(execute(compile_text(text)), expected)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_traits_and_impls(self) -> None:
        shapes = textwrap.dedent("""\
            trait Shape =
              def area(self) -> Int32
              def twice(self) -> Int32 = self.area() * 2
            trait Describe =
              def size(self) -> Int32
            struct Square { side: Int32 }
            struct Rect { w: Int32, h: Int32 }
              def square(side: Int32) -> Rect = Rect { w = side, h = side }
              # The type's own method wins over the trait's.
              def twice(self) -> Int32 = 7
            struct Box<T: Shape> { value: T }
              def area(self) -> Int32 = self.value.area()
            impl Square: Shape =
              def area(self) -> Int32 = self.side * self.side
            impl Rect: Shape =
              def area(self) -> Int32 = self.w * self.h
            # A blanket impl: every Shape describes itself.
            for<T: Shape>
            impl T: Describe =
              def size(self) -> Int32 = self.area() + 1
            trait Sized: Shape
            impl Square: Sized
            struct Main
              def total<S: Shape>(shape: S) -> Int32 = shape.twice()
              def sized<S: Sized>(shape: S) -> Int32 = shape.area() + 1
            """)
        cases = (
            # A bound of a trait gives its supertraits' methods too.
            ("def main() -> Int32 = Main::sized(Square { side = 2 })", "5"),
            ("def main() -> Int32 = Main::total(Square { side = 3 })", "18"),
            ("def main() -> Int32 = Rect::square(2).twice()", "7"),
            ("def main() -> Int32 = Main::total(Rect::square(2))", "8"),
            (
                "def main() -> Int32 = Box { value = Rect { w = 2, h = 5 } }.area()",
                "10",
            ),
            ("def main() -> Int32 = Square { side = 2 }.size() * 2", "10"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                self.assertEqual(
                    execute(compile_text(shapes + "    " + main)), expected
                )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_enums_and_match(self) -> None:
        enums = textwrap.dedent("""\
            enum Color
              | Red
              | Green
              | Rgb { r: Int32, g: Int32, b: Int32 }

              def score(self) -> Int32 =
                match self with
                  | Color::Red -> 1
                  | Color::Green -> (2 | 8)
                  | Color::Rgb { r, g = 0, b } -> r + b
                  | Color::Rgb { r, g } -> r * g
            enum List<T>
              | Empty
              | Cons { head: T, tail: &List<T> }

              def length(self) -> Int32 =
                match self with
                  | List::Empty -> 0
                  | List::Cons { tail } -> 1 + tail.length()
            struct Point { x: Int32, y: Int32 }
            struct Main
              def at(p: Point) -> Int32 =
                match p with
                  | Point { x = 0, y } -> y
                  | Point { x, y = 1 } -> x * 10
                  | _ -> -1
            """)
        cases = (
            (
                "List::Cons { head = 1, tail = &List::Cons { head = 2, tail = &List<Int32>::Empty } }.length()",
                "2",
            ),
            ("var empty: List<Bool> = List::Empty; empty.length()", "0"),
            ("Color::Red.score()", "1"),
            ("Color::Green.score()", "10"),
            ("Color::Rgb { r = 2, g = 0, b = 5 }.score()", "7"),
            ("Color::Rgb { r = 2, g = 3, b = 5 }.score()", "6"),
            ("Main::at(Point { x = 0, y = 4 })", "4"),
            ("Main::at(Point { x = 3, y = 1 })", "30"),
            ("Main::at(Point { x = 3, y = 2 })", "-1"),
            ("match true with | true -> 1 | false -> 0", "1"),
            ("match 5 with | 4 -> 0 | n -> n * 2", "10"),
            ("var Point { x, y = b } = Point { x = 4, y = 5 }; x * 10 + b", "45"),
            ("var _ = 3; var () = (); 8", "8"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                program = enums + "    def main() -> Int32 = " + main
                self.assertEqual(execute(compile_text(program)), expected)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_modules(self) -> None:
        files = {
            "src/geo/points.volute": """\
                export { Point, Area }
                struct Point { x: Int32, y: Int32 }
                  def sum(self) -> Int32 = self.x + self.y
                struct Hidden
                trait Area =
                  def area(self) -> Int32
                impl Point: Area =
                  def area(self) -> Int32 = self.x * self.y
                """,
            "src/other.volute": """\
                export { Point, Maker }
                # Another Point, which must not collide with geo.points'.
                struct Point { z: Int64 }
                struct Maker
                  def make() -> Point = Point { z = 7 }
                  def z(p: Point) -> Int32 = Int32(p.z)
                """,
            "app/main.volute": """\
                import {
                  geo.points { Point, Area }
                  other { Maker }
                }
                struct Main
                  def total<T: Area>(shape: T) -> Int32 = shape.area()
                  def main() -> Int32 =
                    var p = Point { x = 2, y = 3 };
                    p.sum() * 1000 + Main::total(p) * 10 + Maker::z(Maker::make())
                """,
        }
        self.assertEqual(execute(load_program(files)), "5067")
        # A module `pkg.volute` sits beside its sibling `pkg/` directory and can re-export symbols;
        # entry scripts outside `src/` may share its stem (`app/pkg.volute`) without colliding.
        pkg_files = {
            "src/pkg/inner.volute": """\
                export { Value }
                struct Value { n: Int32 }
                  def doubled(self) -> Int32 = self.n * 2
                """,
            "src/pkg.volute": """\
                export { Value }
                import { pkg.inner { Value } }
                """,
            "app/pkg.volute": """\
                import { pkg { Value } }
                struct Main
                  def main() -> Int32 = Value { n = 21 }.doubled()
                """,
        }
        self.assertEqual(execute(load_program(pkg_files, entry="app/pkg.volute")), "42")
        # `__lib__.volute` is not resolved as a directory module, and entry scripts under `app/` cannot be imported.
        with self.assertRaises(UserError) as raised:
            load_program(
                {
                    "src/legacy/__lib__.volute": "export { Value } struct Value",
                    "app/main.volute": "import { legacy { Value } } struct Main",
                }
            )
        self.assertEqual(raised.exception.id, "missing-module")
        with self.assertRaises(UserError) as raised:
            load_program(
                {
                    "app/helper.volute": "export { Helper } struct Helper",
                    "app/main.volute": "import { helper { Helper } } struct Main",
                }
            )
        self.assertEqual(raised.exception.id, "missing-module")
        # Entry files can explicitly import prelude submodules through `parse_program`.
        self.assertEqual(
            execute(
                load_program(
                    {
                        "app/main.volute": """\
                            import { prelude.heap { Heap } }
                            struct Main
                              def main() -> Int32 =
                                var p = Heap::alloc(8, 8, 0);
                                Heap::free(p);
                                1
                            """,
                    }
                )
            ),
            "1",
        )
        failures = {
            "import { geo.points { Hidden } } struct Main": "missing-symbol",
            "import { nowhere { Thing } } struct Main": "missing-module",
            "import { geo.points { Point } } struct Point": "duplicate-name",
            "import { geo.points { Point } } struct Main impl Point = def f() = ()": "orphan-impl",
            # A builtin type belongs to no module.
            "struct Main impl Text = def f() = ()": "orphan-impl",
            # A trait's methods are in scope only where the trait is.
            "import { geo.points { Point } } struct Main "
            "def main() = var s = Point { x = 1, y = 2 }.area(); ()": "missing-method",
        }
        for main, id_ in failures.items():
            with self.subTest(main=main), self.assertRaises(UserError) as raised:
                load_program({**files, "app/main.volute": main})
            self.assertEqual(raised.exception.id, id_)
        # A generic method's parameter types mean what they do where they
        # are written: `Hidden` and `Self` are not the caller's.
        hints = {
            "src/lib.volute": """\
                export { Lib }
                struct Hidden { n: Int64 }
                struct Lib { n: Int64 }
                  def hidden() -> Hidden = Hidden { n = 4 }
                  def sum<U>(self, h: Hidden, other: Self, keep: U) -> Int64 =
                    self.n + h.n + other.n
                """,
            "app/main.volute": """\
                import { lib { Lib } }
                struct Main
                  def main() -> Int32 =
                    Int32(Lib { n = 1 }.sum(Lib::hidden(), Lib { n = 2 }, true))
                """,
        }
        self.assertEqual(execute(load_program(hints)), "7")
        # `prelude` and `std` are reserved stdlib namespaces: workspace files under `src/`
        # cannot shadow them or be compiled as stdlib modules.
        with self.assertRaises(UserError) as raised:
            load_program(
                {
                    "app/main.volute": "import { prelude { Thing } } struct Main",
                    "src/prelude.volute": "export { Thing } struct Thing",
                }
            )
        self.assertEqual(raised.exception.id, "missing-symbol")
        for reserved in ("src/prelude.volute", "src/std/webgpu.volute"):
            with (
                self.subTest(reserved=reserved),
                self.assertRaises(UserError) as raised,
            ):
                load_program({reserved: "struct Main def main() = ()"}, entry=reserved)
            self.assertEqual(raised.exception.id, "duplicate-name")
        for reserved_name in ("prelude", "prelude.extra", "std", "std.webgpu"):
            with (
                self.subTest(reserved_name=reserved_name),
                self.assertRaises(UserError) as raised,
            ):
                parser.Parser().program_from_file(reserved_name, parse("struct Main"))
            self.assertEqual(raised.exception.id, "duplicate-name")
        # Nor does a declaration or a type parameter take a name a type has.
        for text in (
            "struct Int32 { flag: Bool }",
            "enum Self | A",
            "struct S def f<Text>(x: Text) = ()",
            "struct P struct S def f<P>(x: P) = ()",
            "struct B<T> { x: T } def f<T>(self, y: T) = ()",
        ):
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(f"struct Main {text}")
            self.assertEqual(raised.exception.id, "duplicate-name")
        # Taking one of the prelude's names is reported where it is declared.
        with self.assertRaises(UserError) as raised:
            compile_text("struct Main\n\nstruct Display")
        self.assertEqual(raised.exception.id, "duplicate-name")
        self.assertEqual(raised.exception.loc.span.beg.line, 2)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_floats_are_formatted_in_volute(self) -> None:
        program = textwrap.dedent("""\
            import { prelude.heap { Ptr } }

            struct Bits
              def f64(bits: UInt64) -> Float64 =
                var b = bits;
                *(Ptr::from_addr<Float64>((&b).raw().addr()))

              def f32(bits: UInt32) -> Float32 =
                var b = bits;
                *(Ptr::from_addr<Float32>((&b).raw().addr()))

            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"

            struct Main
              def next(state: UInt64) noa -> UInt64 =
                state * 6364136223846793005 + 1442695040888963407

              def main() =
                var i: Int32 = 0;
                var state: UInt64 = 88172645463325252;
                while i < 1500 do
                ( Print::print(fmt("{}\\n", Bits::f64(state)));
                  state = Main::next(state);
                  i = i + 1 );
                i = 0;
                state = 1234567890123456789;
                while i < 1500 do
                ( Print::print(fmt("{}\\n", Bits::f32(UInt32(state >> 32))));
                  state = Main::next(state);
                  i = i + 1 );
                i = 0;
                while i < 1500 do
                ( var wide = Float64(i) / 1000.0;
                  var narrow = Float32(i) / 1000.0;
                  Print::print(fmt("{} {} {}\\n", wide, narrow, Float64(i) / -7.0));
                  i = i + 1 );
                var e64: UInt64 = 0;
                while e64 < 2047 do
                ( var bits = e64 << 52;
                  var above = Bits::f64(bits + 1);
                  var last = Bits::f64(bits + 4503599627370495);
                  Print::print(fmt("{} {} {}\\n", Bits::f64(bits), above, last));
                  e64 = e64 + 9 );
                var e32: UInt32 = 0;
                while e32 < 255 do
                ( var bits = e32 << 23;
                  var above = Bits::f32(bits + 1);
                  var last = Bits::f32(bits + 8388607);
                  Print::print(fmt("{} {} {}\\n", Bits::f32(bits), above, last));
                  e32 = e32 + 1 );
                var tiny: UInt64 = 1;
                while tiny < 200 do
                ( var narrow = Bits::f32(UInt32(tiny));
                  Print::print(fmt("{} {}\\n", Bits::f64(tiny), narrow));
                  tiny = tiny + 1 );
                i = 1;
                while i < 1200 do
                ( var large = Float32(i) * 1e18;
                  var small = Float32(i) * 1e-9;
                  Print::print(
                    fmt("{} {} {} {}\\n", Float64(i) * 1e18, Float64(i) * 1e-9, large, small)
                  );
                  i = i + 1 )
            """)

        def narrow(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        def of_bits(bits: int, kind: str) -> float:
            stored = bits.to_bytes(8 if kind == "<d" else 4, "little")
            return cast(float, struct.unpack(kind, stored)[0])

        expected: list[str] = []
        state = 88172645463325252
        for _ in range(1500):
            expected.append(spell_float(of_bits(state, "<d"), 53))
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        state = 1234567890123456789
        for _ in range(1500):
            expected.append(spell_float(of_bits(state >> 32, "<f"), 24))
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        for i in range(1500):
            expected.append(spell_float(i / 1000.0, 53))
            expected.append(spell_float(narrow(narrow(i) / narrow(1000.0)), 24))
            expected.append(spell_float(i / -7.0, 53))
        for e in range(0, 2047, 9):
            for bits in ((e << 52), (e << 52) + 1, (e << 52) + 4503599627370495):
                expected.append(spell_float(of_bits(bits, "<d"), 53))
        for e in range(255):
            for bits in ((e << 23), (e << 23) + 1, (e << 23) + 8388607):
                expected.append(spell_float(of_bits(bits, "<f"), 24))
        for bits in range(1, 200):
            expected.append(spell_float(of_bits(bits, "<d"), 53))
            expected.append(spell_float(of_bits(bits, "<f"), 24))
        for i in range(1, 1200):
            expected.append(spell_float(i * 1e18, 53))
            expected.append(spell_float(i * 1e-9, 53))
            expected.append(spell_float(narrow(narrow(i) * narrow(1e18)), 24))
            expected.append(spell_float(narrow(narrow(i) * narrow(1e-9)), 24))
        self.assertEqual(run(program).split(), expected)

        # How JavaScript spells boundary values, which the reference agrees with.
        cases = {
            "1e21": "1e+21",
            "999999999999999900000.0": "999999999999999900000",
            "123456789012345680000.0": "123456789012345680000",
            "1e-7": "1e-7",
            "0.000001": "0.000001",
            "2.5e-5": "0.000025",
            "123456.789": "123456.789",
            "100.0": "100",
            "0.1 + 0.2": "0.30000000000000004",
            "5e-324": "5e-324",
            "1.7976931348623157e308": "1.7976931348623157e+308",
            "-1.5e300": "-1.5e+300",
            "0.0": "0",
            "-0.0": "0",
            "0.0 / 0.0": "NaN",
            "1.0 / 0.0": "Infinity",
            "-1.0 / 0.0": "-Infinity",
            "(var f: Float32 = 0.1; f)": "0.1",
            "(var f: Float32 = 16777217.0; f)": "16777216",
            "(var f: Float32 = 3.4028235e38; f)": "3.4028235e+38",
            "(var f: Float32 = 1e-45; f)": "1e-45",
            "(var f: Float32 = 0.000244140625; f)": "0.00024414062",
            "(var f: Float32 = 0.0; f / f)": "NaN",
            "(var f: Float32 = -0.0; f)": "0",
        }
        body = ";\n".join(f"show({case})" for case in cases)
        answers = "".join(f"{answer}\n" for answer in cases.values())
        self.assertEqual(run(main_program(body)), answers)
        self.assertEqual(spell_float(0.1 + 0.2, 53), "0.30000000000000004")
        self.assertEqual(spell_float(narrow(0.000244140625), 24), "0.00024414062")
        self.assertEqual(spell_float(1e21, 53), "1e+21")

        # No number's text comes from the host, and a program that prints no
        # float does not carry the powers of ten, of which `10^0` is `2^127`.
        src = c.emit(compile_text(main_program(body))).source
        power_zero = ", ".join(["0"] * 15 + ["128"])
        self.assertNotIn("volute_runtime__format", src)
        self.assertIn(power_zero, src)
        without = c.emit(compile_text(main_program("show(1)"))).source
        self.assertNotIn(power_zero, without)
        self.assertLess(len(without), len(src) - 9872)

        # Every entry of `prelude.powers` is `10^e` scaled into `[2^127, 2^128)`.
        powers = parser.prelude()["prelude.powers"]
        powers_impl = next(
            d
            for d in powers.definitions
            if isinstance(d, ast.Impl)
            and isinstance(d.type, ast.IdType)
            and d.type.name == "Powers"
        )
        index_expr = powers_impl.defs[0].body
        assert isinstance(index_expr, ast.IndexExpr)
        assert isinstance(index_expr.receiver, ast.ArrayExpr)
        found: list[int] = []
        for entry in index_expr.receiver.elements:
            assert isinstance(entry, ast.StructExpr)
            low_node = next(f.value for f in entry.fields if f.name == "low")
            high_node = next(f.value for f in entry.fields if f.name == "high")
            assert (
                isinstance(low_node, ast.LiteralExpr)
                and isinstance(low_node.value, int)
                and isinstance(high_node, ast.LiteralExpr)
                and isinstance(high_node.value, int)
            )
            found.append(low_node.value + (high_node.value << 64))

        def ten(e: int) -> int:
            exact = Fraction(10) ** e
            log2 = exact.numerator.bit_length() - exact.denominator.bit_length()
            log2 -= Fraction(2) ** log2 > exact
            return math.ceil(exact * Fraction(2) ** (127 - log2))

        self.assertEqual(found, [ten(e) for e in range(-292, 325)])

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_constant_array_lowering(self) -> None:
        declarations = textwrap.dedent("""\
            struct Pair { a: UInt16, b: Int64 }
            enum Tag
              | One { n: Int32 }
              | Two { x: Int32, y: Int32 }
            struct Marker
            struct Side
              def bump(count: *Int32) -> Marker =
                *count = *count + 1;
                Marker {}
            """)
        body = textwrap.dedent("""\
            var i: USize = 1;
            var p = [Pair { a = 7, b = -10 }, Pair { a = 42, b = 999999999999 }][i];
            var t = [Tag::One { n = 3 }, Tag::Two { x = 4, y = 5 }][i];
            var sum = match t with
              | Tag::One { n } -> n
              | Tag::Two { x, y } -> x + y;
            var zeros: [16]UInt8 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            zeros[3] = 9;
            var hits: Int32 = 0;
            var _ = [Side::bump((&hits).raw()), Side::bump((&hits).raw())][0];
            show(fmt("{} {} {} {} {}", p.a, p.b, sum, zeros[3] + zeros[0], hits))
            """)
        self.assertEqual(
            run(main_program(body, declarations)), "42 999999999999 9 9 2\n"
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_fmt(self) -> None:
        program = textwrap.dedent("""\
            struct P { x: Int32, y: Int32 }
            impl P: Display =
              def display(self) -> Text = fmt("({}, {})", self.x, self.y)
            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"
            struct Main
              def main() =
                var small: UInt8 = 255;
                var big: UInt64 = 18446744073709551615;
                var point = fmt("{}", P { x = 1, y = -2 });
                Print::print(
                  fmt(
                    "n={} {} {} {} {} {} {}{{}}\\n",
                    -7, small, big, 1 << 4, true, 2.5, point,
                  )
                );
                Print::print(fmt("{}{}{}", "é".concat(""), "".concat("ü"), point.concat("!\\n")));
                var tenth: Float32 = 0.1;
                var large: Float32 = 16777217.0;
                var third = Float32(1.0 / 3.0);
                Print::print(
                  fmt("{} {} {} {} {}\\n", tenth, large, third, -tenth / 0.0, Float64(tenth))
                )
            """)
        self.assertEqual(
            run(program),
            "n=-7 255 18446744073709551615 16 true 2.5 (1, -2){}\néü(1, -2)!\n"
            "0.1 16777216 0.33333334 -Infinity 0.10000000149011612\n",
        )
        cases = {
            # Braces, no values, one value alone, a trailing comma, a receiver.
            'Print::print(fmt("{{}} and {{{}}}\\n", 1,))': "{} and {1}\n",
            'Print::print(fmt("plain\\n"))': "plain\n",
            'Print::print(fmt("{}", "alone\\n"))': "alone\n",
            'show(fmt("a{}", 12).utf8().len())': "3\n",
            # Values are evaluated once each, left to right.
            'var one = fmt("{}", 1); show(fmt("{}{}{}", one, fmt("<{}>", one), one))': "1<1>1\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        failures = {
            'Print::print(fmt("{} {}", 1))': "argument-count",
            'Print::print(fmt("none", 1))': "argument-count",
            'Print::print(fmt("{}", Main {}))': "unsatisfied-bound",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program(body))
                self.assertEqual(raised.exception.id, id_)
        for literal in ('"{x}"', '"{"', '"}"', '"{0}"', '"{} }"'):
            with self.subTest(literal=literal):
                with self.assertRaises(UserError) as raised:
                    parse(main_program(f"Print::print(fmt({literal}, 1))"))
                self.assertEqual(raised.exception.id, "invalid-format")
        # `<<` shifts integers, and nothing else.
        shift = "struct Main def main() -> Int32 = 1 << 4"
        self.assertEqual(execute(compile_text(shift)), "16")
        with self.assertRaises(UserError) as raised:
            compile_text("struct S struct Main def main() = var x = S {} << 1; ()")
        self.assertEqual(raised.exception.id, "unsatisfied-bound")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_include_str(self) -> None:
        files = {
            "app/main.volute": """\
                import { gfx.shaders { Shaders } }
                struct Print
                  extern def print(text: Text) noa from "volute_runtime__print_utf8"
                struct Main
                  def vertex() noa -> Text = include_str("tri.wgsl")
                  def common() noa -> Text = include_str("../shared/common.wgsl",)
                  def empty() noa -> Text = include_str("empty.txt")
                  def main() =
                    Print::print(Main::vertex());
                    Print::print(Main::common());
                    Print::print(Shaders::fragment());
                    Print::print(fmt("empty={}\\n", Main::empty().len()))
                """,
            "app/tri.wgsl": "@vertex\nfn vs() -> @builtin(position) vec4f { return vec4f(0.0); }\n",
            "app/empty.txt": "",
            "shared/common.wgsl": "// shared é🐚\n",
            "src/gfx/shaders.volute": """\
                export { Shaders }
                struct Shaders
                  def fragment() noa -> Text = include_str("frag.wgsl")
                """,
            "src/gfx/frag.wgsl": "@fragment\nfn fs() -> @location(0) vec4f { return vec4f(1.0); }\n",
        }
        stdout, stderr = run_program(load_program(files))
        self.assertEqual(stderr, "")
        self.assertEqual(
            stdout,
            "@vertex\nfn vs() -> @builtin(position) vec4f { return vec4f(0.0); }\n"
            "// shared é🐚\n"
            "@fragment\nfn fs() -> @location(0) vec4f { return vec4f(1.0); }\n"
            "empty=0\n",
        )
        for bad_path in ("missing.wgsl", "", "/shader.wgsl", "."):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(UserError) as raised:
                    load_program(
                        {
                            "app/main.volute": (
                                f'struct Main def main() -> Text = include_str("{bad_path}")'
                            )
                        }
                    )
                self.assertEqual(raised.exception.id, "include-failed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.bin").write_bytes(b"\xff\xfe")
            main_path = root / "main.volute"
            main_path.write_text(
                'struct Main def main() -> Text = include_str("bad.bin")'
            )
            with self.assertRaises(UserError) as raised:
                parsed = parser.Parser().parse_program(main_path, root / "src")
                tir.elaborate(parsed, "Main")
            self.assertEqual(raised.exception.id, "include-failed")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_bindings_stay_apart(self) -> None:
        # Expressions that start at one place bind locals of one name.
        cases = {
            "var s = [[1, 2].span(), [3, 4].span()].span(); show(s[1][0])": "3\n",
            "var s = [1, 2, 3, 4].span(); show(s.subspan(1, 3).subspan(1, 2)[0])": "3\n",
            'Print::print("a".concat("b").concat("c\\n"))': "abc\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_arrays_that_are_not_stored_check_their_index(self) -> None:
        self.assertEqual(
            run(
                main_program('var xs = [(), ()]; var u = xs[1]; Print::print("in\\n")')
            ),
            "in\n",
        )
        for body in (
            'var xs = [(), ()]; var u = xs[2]; Print::print("out\\n")',
            "var xs: [0]Int32 = []; show(xs[0])",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body))

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_text_literals(self) -> None:
        # Longer than an instruction can list; equal literals share their data.
        long = "x" * 20000
        text = main_program(f'Print::print("{long}\\n"); Print::print("{long}\\n")')
        self.assertEqual(run(text), (long + "\n") * 2)
        self.assertEqual(
            c.emit(compile_text(text)).source.count(", ".join(["120"] * 20000)), 1
        )
        escapes = r'Print::print("\t|\\|\"|\u{e9}|\u{1F41A}|\0|\n")'
        self.assertEqual(run(main_program(escapes)), '\t|\\|"|é|🐚|\0|\n')
        for literal in (
            r'"\q"',
            r'"\x41"',
            r'"\u00e9"',
            r'"\u{D800}"',
            r'"\u{110000}"',
            r'"\N{BULLET}"',
        ):
            with self.subTest(literal=literal), self.assertRaises(UserError) as raised:
                parse(main_program(f"Print::print({literal})"))
            self.assertEqual(raised.exception.id, "invalid-escape")
        with self.assertRaises(UserError) as raised:
            parse(r'struct E extern def f() from "\x"')
        self.assertEqual(raised.exception.id, "invalid-escape")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_number_rules(self) -> None:
        cases = {
            # A sign written on a literal is part of the literal.
            "var x: Int64 = -1; show(x)": "-1\n",
            "var x: Int8 = -128; show(x)": "-128\n",
            "var x: Int32 = -2147483648; show(x)": "-2147483648\n",
            'var a: Int64 = -9223372036854775808; var b: Int64 = 0; var c: UInt64 = 18446744073709551615; show(fmt("{} {} {}", a, b, c))': "-9223372036854775808 0 18446744073709551615\n",
            "var n: Int64 = 5; show(n == -1); show(-1 + n)": "false\n4\n",
            "var f: Float32 = -0.5; show(f); show(f * 3.0)": "-0.5\n-1.5\n",
            # A float saturates at a narrow integer's limits, as at a wide one's.
            "show(Int8(300.0)); show(Int8(-300.0)); show(UInt8(300.0)); show(UInt8(-1.0))": "127\n-128\n255\n0\n",
            "show(Int16(1.0e9)); show(Int32(3.0e10)); show(Int8(0.0 / 0.0))": "32767\n2147483647\n0\n",
            # Integers wrap around, and a shift count is taken modulo the width.
            "var x: Int32 = 2147483647; show(x + 1)": "-2147483648\n",
            "var x: Int8 = -128; show(x - 1); show(x % -1); show(x / 2)": "127\n0\n-64\n",
            "var b: Int8 = 1; show(b << 9); show(b << 7 >> 15)": "2\n-1\n",
            "var u: UInt16 = 1; show(u << 17); show(1 << 33)": "2\n2\n",
            # `&`, `^`, and `|` all bind tighter than a comparison.
            "var x: Int32 = 6; show(x & 1 == 0); show(x ^ 3 == 5); show(1 | 2 == 3)": "true\ntrue\ntrue\n",
            # Expected type propagates into value-preserving unary/binary expressions.
            'var y: Float32 = 1.0 / 2.0; var z: Float32 = -(1.0 + 2.0) / 2.0; var n: Int64 = 1 + 2; var m: Int64 = -(1); var u: UInt8 = ~0; show(fmt("{} {} {} {} {}", y, z, n, m, u))': "0.5 -1.5 3 -1 255\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        # The least value divided by -1 traps at every width, as a zero divisor does.
        for body in (
            "var x: Int8 = -128; show(x / -1)",
            "var x: Int16 = -32768; show(x / -1)",
            "var x: Int32 = -2147483648; show(x / -1)",
            "var x: UInt8 = 1; show(x / 0)",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body))
        failures = {
            "var x: UInt8 = -1; ()": "literal-out-of-range",
            "var x: Int8 = 128; ()": "literal-out-of-range",
            "show(1e999)": "literal-out-of-range",
            "var f: Float32 = 1e39; ()": "literal-out-of-range",
            "var x: UInt32 = 5; show(-x)": "unsatisfied-bound",
            # Explicit mismatched operand types still fail against the expected type.
            "var x: Int32 = Int64(1) + 2; ()": "type-mismatch",
            "var x: UInt8 = 1 + Int32(2); ()": "type-mismatch",
            "var y: Float32 = Float64(1.0) / 3.0; ()": "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_patterns_are_checked(self) -> None:
        declarations = textwrap.dedent("""\
            enum E
              | A { value: Int32 }
              | B
            derive(PartialEq)
            enum One
              | Only { value: Int32 }
            struct P { x: Bool, y: Bool }
            """)
        cases = {
            # A case alone matches whatever its fields hold.
            "show(match E::A { value = 3 } with | E::A -> 1 | E::B -> 2)": "1\n",
            # A text pattern compares with `eq`.
            'show(match "b" with | "a" -> 1 | "b" -> 2 | _ -> 3)': "2\n",
            # The derived `eq` of an enum of one case has no arm for another.
            "show(One::Only { value = 1 } == One::Only { value = 1 }); show(One::Only { value = 1 } == One::Only { value = 2 })": "true\nfalse\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        failures = {
            # An arm the arms before it leave nothing for.
            "show(match true with | _ -> 1 | true -> 2)": "unreachable-arm",
            "show(match true with | true -> 1 | false -> 2 | _ -> 3)": "unreachable-arm",
            "show(match 5 with | 1 -> 1 | 1 -> 2 | _ -> 3)": "unreachable-arm",
            'show(match "a" with | "a" -> 1 | "a" -> 2 | _ -> 3)': "unreachable-arm",
            "show(match E::B with | E::A { value = _ } -> 1 | E::B -> 2 | E::A { value = 3 } -> 3)": "unreachable-arm",
            "show(match P { x = true, y = true } with | P { x = true } -> 1 | P { x = false } -> 2 | P { y = true } -> 3)": "unreachable-arm",
            'show(match "a" with | "a" -> 1)': "non-exhaustive-match",
            # A case is built from exactly its fields, and tested by their names.
            "var e = E::A; ()": "field-mismatch",
            "var e = E::A { other = 1 }; ()": "field-mismatch",
            "var e = E::A { value = 1, value = 2 }; ()": "duplicate-name",
            "show(match E::B with | E::A { other } -> 1 | _ -> 2)": "missing-field",
            "show(match E::B with | E::A { value, value } -> 1 | _ -> 2)": "duplicate-name",
            # A pattern names its type as an expression does: through the scope.
            "show(match E::B with | F::B -> 1 | _ -> 2)": "missing-symbol",
            "show(match E::B with | One::Only { value = _ } -> 1 | _ -> 2)": "pattern-mismatch",
            "show(match P { x = true, y = true } with | E { x } -> 1)": "pattern-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)
        # `var _ =` drops a value on purpose, and earlier arms may leave a rest.
        self.assertEqual(
            run(
                main_program(
                    "var _ = 1 + 2; show(match E::A { value = 3 } with | E::A { value = 3 } -> 1 | E::A { value = _ } -> 2 | E::B -> 3)",
                    declarations,
                )
            ),
            "1\n",
        )
        # So does `;`, whatever the type of what it drops.
        self.assertEqual(
            run(main_program("1 + 2; E::A { value = 3 }; show(4)", declarations)), "4\n"
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_a_trait_names_its_method(self) -> None:
        declarations = textwrap.dedent("""\
            trait A =
              def name(self) -> Text
              def twice<T>(self, value: T) -> T = value
            trait B =
              def name(self) -> Text
            struct S
            impl S: A =
              def name(self) -> Text = "a"
            impl S: B =
              def name(self) -> Text = "b"
            struct G
              def both<T: A + B>(value: T) -> Text = A::name(value).concat(B::name(value))
            """)
        body = 'show(fmt("{}{}{}", A::name(S {}), B::name(S {}), G::both(S {}))); show(A::twice<Int32>(S {}, 7)); show(A::twice(S {}, 8))'
        self.assertEqual(run(main_program(body, declarations)), "abab\n7\n8\n")
        failures = {
            "show(S {}.name())": "ambiguous-method",
            "show(A::name())": "receiver-mismatch",
            "show(A::name(1))": "unsatisfied-bound",
            "show(A::missing(S {}))": "missing-method",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_methods_are_checked_where_they_are_declared(self) -> None:
        # Nothing here is called by `main`, which only prints.
        failures = {
            'struct Dead\n  def broken() -> Int32 = "text"': "type-mismatch",
            "struct Dead\n  def show<T>(x: T) -> Text = x.name()": "missing-method",
            "struct Dead\n  def one<T>() -> T = 1": "type-mismatch",
            "trait Tr =\n  def f(self) -> Int32 = self.missing()": "missing-method",
            "trait Shape =\n  def area(self) -> Int32\nstruct Sq\nimpl Sq: Shape =\n  def area(self, extra: Bool) -> Int32 = 1": "signature-mismatch",
            "trait Shape =\n  def area(self) -> Int32\nstruct Sq\nimpl Sq: Shape =\n  def area(self) -> Int64 = 1": "signature-mismatch",
            # A method's type parameter needs the bounds the trait gives it.
            "trait Tr =\n  def f<T>(self, x: T) -> T\nstruct S\nimpl S: Tr =\n  def f<T: Eq>(self, x: T) -> T = x": "signature-mismatch",
            'trait Show =\n  def show(self) -> Text\nimpl Int32: Show =\n  def show(self) -> Text = "int"\nfor<T>\nimpl T: Show =\n  def show(self) -> Text = "any"': "overlapping-impls",
            "struct P\n  def f() -> Int32 = 1\n  def f() -> Int32 = 2": "duplicate-name",
            "trait Tr =\n  def f(self) -> Int32\nstruct B<T> { x: T }\nfor<T>\nimpl B<T>: Tr =\n  def f(self) -> Int32 = 1\nimpl B<Int32>: Tr =\n  def f(self) -> Int32 = 2": "overlapping-impls",
            "struct NoEq\nderive(PartialEq)\nstruct F { f: NoEq }": "unsatisfied-bound",
            "trait SubTrait: PartialEq\nstruct B<T> { x: T }\nfor<T>\nimpl B<T>: SubTrait": "unsatisfied-bound",
        }
        for declarations, id_ in failures.items():
            with self.subTest(declarations=declarations):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program('Print::print("x")', declarations))
                self.assertEqual(raised.exception.id, id_)
        # One check of a generic body holds for every type: bounds give their
        # traits' methods and their supertraits', and a trait's own method
        # sees what `Self` must implement.
        declarations = textwrap.dedent("""\
            trait Named =
              def name(self) -> Text
            trait Loud: Named =
              def shout(self) -> Text = fmt("{}!", self.name())
            trait Pick =
              def pick<U>(self, value: U) -> U
            struct S { n: Int32 }
            impl S: Named =
              def name(self) -> Text = "s"
            impl S: Loud
            impl S: Pick =
              def pick<V>(self, value: V) -> V = value
            struct G
              def twice<T: Loud>(x: T) -> Text = fmt("{}{}", x.shout(), x.name())
            """)
        body = "show(G::twice(S { n = 2 })); show(S { n = 2 }.pick(3))"
        self.assertEqual(run(main_program(body, declarations)), "s!s\n3\n")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_examples(self) -> None:
        examples = Path(__file__).parent.parent / "examples"
        entries = {
            "arrays_records": ("CollectionDemo", "first 10, total 60\n"),
            "fibonacci": ("Fibonacci", "969323029\n"),
            "generics": ("GenericDemo", "42 hello\n"),
            "hello_world": ("HelloWorld", "Hello, world!\n"),
            "traits": ("TraitDemo", "origin-ish (2, 3)\n"),
            "shapes": ("ShapeDemo", "total area 24\n"),
        }
        assert CC is not None
        with tempfile.TemporaryDirectory() as directory:
            for path in sorted(examples.glob("*.volute")):
                with self.subTest(path=path.name):
                    entry, expected = entries[path.stem]
                    parsed = parser.Parser().parse_program(path, examples)
                    program = mir.lower(tir.elaborate(parsed, entry))
                    output = Path(directory) / path.stem
                    bundle = dist.build(program, output, "native")
                    result = subprocess.run(
                        (str(bundle.entry),),
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertEqual(result.stdout, expected)
                    self.assertEqual(result.stderr, "")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_utf8_runtime_bundles_and_cli(self) -> None:
        text = 'struct Main def main() = Print::print_utf8("héllo 🌍\\n".utf8()); Print::print_utf8("done".utf8()) struct Print extern def print_utf8(text: []UInt8) from "volute_runtime__print_utf8"'
        program = compile_text(text)
        with tempfile.TemporaryDirectory() as directory:
            bundle = dist.build(program, Path(directory) / "native", "native")
            result = subprocess.run(
                (str(bundle.entry),), capture_output=True, text=True, check=True
            )
            self.assertEqual(result.stdout, "héllo 🌍\ndone")
            self.assertEqual(result.stderr, "")
            path = Path(directory) / "hello.volute"
            path.write_text(text)
            cli_native = subprocess.run(
                (
                    sys.executable,
                    "-m",
                    "volute.cli",
                    "build",
                    str(path),
                    "Main",
                    "--target",
                    "native",
                ),
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli_native.returncode, 0, cli_native.stderr)
            native_bin = Path(cli_native.stdout.strip())
            self.assertTrue(native_bin.is_file())
            self.assertTrue(native_bin.with_name("Main.c").is_file())
            self.assertTrue(native_bin.with_name("Main.h").is_file())

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hello.volute"
            path.write_text(
                'struct Main def main() = Print::print_utf8("hello".utf8()) struct Print extern def print_utf8(text: []UInt8) from "volute_runtime__print_utf8"'
            )
            command = [sys.executable, "-m", "volute.cli", "run", str(path), "Main"]
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "hello")
            path.write_text("struct Main def main() = var x = 1 / 0; ()")
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_pointers_arc_and_leaks(self) -> None:
        declarations = textwrap.dedent("""\
            struct Point { x: Int32, y: Int32 }
              def shift(&self, dx: Int32) = self.x = self.x + dx
              def double_y(&self) = self.y = self.y * 2
              def sum(self) -> Int32 = self.x + self.y
            struct Boxed { arr: [3]Int32, tag: Int32 }
            struct Node { value: Int32, next: Option<&Node> }
            struct Helpers
              def make_point(x: Int32, y: Int32) -> &Point =
                var p = Point { x = x, y = y };
                &p
              def box_param(n: Int32) -> &Int32 = &n
              def field_ref() -> &Int32 =
                var p = Point { x = 11, y = 22 };
                &p.y
              def array_elem_ref() -> &Int32 =
                var b = Boxed { arr = [10, 20, 30], tag = 7 };
                &b.arr[1]
              def array_span() -> []Int32 =
                var b = Boxed { arr = [4, 5, 6], tag = 1 };
                b.arr.span()
              def weak_value(w: ^Int32) -> Int32 =
                match w.upgrade() with
                | Option::Some { value } -> *value
                | Option::None -> -1
            """)
        cases = {
            # Local heap promotion & deref assignment.
            'var p = Helpers::make_point(3, 4); p.shift(2); p.double_y(); show(fmt("{} {} {}", p.x, p.y, p.sum()))': "5 8 13\n",
            "var n = Helpers::box_param(7); *n = *n + 5; show(*n)": "12\n",
            # Interior pointers keep the root allocation alive after it leaves scope.
            "var y = Helpers::field_ref(); *y = *y + 1; show(*y)": "23\n",
            "var e = Helpers::array_elem_ref(); show(*e)": "20\n",
            # Escaping span over a struct's array field retains the struct allocation.
            "var s = Helpers::array_span(); s[2] = 60; show(s[0] + s[1] + s[2])": "69\n",
            # Weak pointer upgrades to Some while strong ref lives, and None once dropped.
            'var alive = &42; var w = alive.downgrade(); var before = Helpers::weak_value(w); alive = &99; var after = Helpers::weak_value(w); show(fmt("{} {}", before, after))': "42 -1\n",
            # Interior weak pointer tracks the root allocation's lifetime.
            'var p = &Point { x = 1, y = 77 }; var wy = (&p.y).downgrade(); var a = Helpers::weak_value(wy); p = &Point { x = 0, y = 0 }; var b = Helpers::weak_value(wy); show(fmt("{} {}", a, b))': "77 -1\n",
            # Raw C pointers: `.raw()`, `.offset()`, `.addr()`, deref read/write, equality.
            'var a = [10, 20, 30]; var s = a.span(); var r = s.raw(); var r2 = r.offset(2); *r2 = 99; show(fmt("{} {} {}", *r, a[2], r.offset(2) == r2))': "10 99 true\n",
            # Reassigning a linked node (`head = next`) drops old head without UAF.
            "var head = &Node { value = 1, next = Option::Some { value = &Node { value = 2, next = Option::None } } }; head = (match head.next with | Option::Some { value } -> value | Option::None -> head); show(head.value)": "2\n",
            # Text is immutable: `.len()` / `.byte(i)` read without copying, `.utf8()` returns a mutable copy.
            'var s = "abc"; var b = s.utf8(); b[0] = 65; show(fmt("{} {} {} {}", s, s.len(), s.byte(0), b[0]))': "abc 3 97 65\n",
            # Loop allocating and freeing ARC boxes + early break leaks nothing.
            "var i = 0; var total = 0; loop (var p = &Point { x = i, y = i * 2 }; total = total + p.x; i = i + 1; if i == 500 then break else ()); show(total)": "124750\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        # Direct recursive value types have infinite size.
        for bad in (
            "struct Loop { next: Loop } struct Main def main() = var p: Option<Loop> = Option::None; ()",
            "enum Bad | End | More { rest: Bad } struct Main def main() = var b = Bad::End; ()",
        ):
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                compile_text(bad)
            self.assertEqual(raised.exception.id, "infinite-size")
        # Weak pointer cannot be dereferenced directly without `.upgrade()`.
        with self.assertRaises(UserError) as raised:
            compile_text(
                main_program(
                    "var p = &1; var w = p.downgrade(); show(*w)", declarations
                )
            )
        self.assertEqual(raised.exception.id, "undefined-operator")
        # Reference cycles are reported to stderr on program exit.
        cycle = textwrap.dedent("""\
            var a = &Node { value = 1, next = Option::None };
            var b = &Node { value = 2, next = Option::Some { value = a } };
            a.next = Option::Some { value = b };
            show(a.value)
            """)
        stdout, stderr = run_both(main_program(cycle, declarations))
        self.assertEqual(stdout, "1\n")
        self.assertIn("leak:", stderr)
        self.assertIn("main.Node", stderr)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_noa_and_alignment(self) -> None:
        # `noa` functions can call `noa` methods, inspect text/spans/weak pointers,
        # and take interior addresses of already-heap-backed `&T`.
        declarations = textwrap.dedent("""\
            trait Metric =
              def weight(self) noa -> Int32
            trait Open =
              def score(self) -> Int32
            struct Pt { x: Int32, y: Int32 }
              def add(self, n: Int32) noa -> Int32 = self.x + self.y + n
              def y_ref(p: &Pt) noa -> &Int32 = &p.y
              def bump(p: &Pt) noa -> Int32 =
                var w = p.downgrade();
                match w.upgrade() with
                  | Option::Some { value } -> *Pt::y_ref(value)
                  | Option::None -> 0
              def scan(xs: []Int32, t: Text) noa -> Int32 =
                var sub = xs.subspan(1, 2);
                var same = if t == "hi" then 1 else 0;
                sub[0] + sub[1] + Int32(t.len()) + Int32(t.byte(0)) + same
            impl Pt: Metric =
              def weight(self) noa -> Int32 = self.x + self.y
            impl Pt: Open =
              # A `noa` impl satisfies a non-`noa` trait method.
              def score(self) noa -> Int32 = self.x * self.y
            struct Alloc
              def box(n: Int32) -> &Int32 = &n
            """)
        body = (
            "var p = &Pt { x = 3, y = 4 }; "
            "var xs = [10, 20, 30].span(); "
            'show(p.add(1) + Pt::bump(p) + Pt::scan(xs, "hi") + p.weight() + p.score())'
        )
        # 8 + 4 + (20 + 30 + 2 + 104 + 1) + 7 + 12 = 188
        self.assertEqual(run(main_program(body, declarations)), "188\n")
        # `noa` rejects allocating calls, local promotion, heap literals, `.span()`, `fmt`,
        # `Heap::alloc`, and non-`noa` trait implementations of `noa` trait methods.
        failures = {
            "struct Bad def f() noa -> &Int32 = Alloc::box(1)": "noa-violation",
            "struct Bad def f() noa -> &Int32 = var x = 1; &x": "noa-violation",
            "struct Bad def f() noa -> &Int32 = &42": "noa-violation",
            "struct Bad def f() noa -> []Int32 = [1, 2].span()": "noa-violation",
            'struct Bad def f() noa -> Text = fmt("x={}", 1)': "noa-violation",
            "struct Bad def f(self) -> Int32 = 1 impl Bad: Metric = def weight(self) -> Int32 = 1": "signature-mismatch",
        }
        for bad, id_ in failures.items():
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                compile_text(main_program("()", declarations + "\n" + bad))
            self.assertEqual(raised.exception.id, id_)
        # Direct call to `Heap::alloc` is forbidden in `noa` even though `Heap::alloc` itself is `noa`.
        with self.assertRaises(UserError) as raised:
            compile_text(
                textwrap.dedent("""\
                    import { prelude.heap { Heap } }
                    struct Main
                      def bad() noa -> USize = Heap::alloc(16, 8, 0)
                      def main() -> Int32 = Int32(Main::bad())
                    """)
            )
        self.assertEqual(raised.exception.id, "noa-violation")
        # Power-of-two alignment in `Heap::alloc` and `Arc::alloc` (including `align > 16`)
        # preserves alignment and frees cleanly with zero leaks.
        aligned = textwrap.dedent("""\
            import {
              prelude.heap { Heap }
              prelude.arc { Arc }
            }
            struct Main
              def check(ptr: USize, align: USize) noa -> Int32 =
                if (ptr & (align - 1)) == 0 then 1 else 0
              def main() -> Int32 =
                var p1 = Heap::alloc(8, 8, 0);
                var p2 = Heap::alloc(16, 16, 0);
                var p3 = Heap::alloc(32, 64, 0);
                var p4 = Heap::alloc(48, 256, 0);
                var a1 = Arc::alloc(16, 32, 0, 0);
                var a2 = Arc::alloc(48, 256, 0, 0);
                var ok = Main::check(p1, 8)
                  + Main::check(p2, 16)
                  + Main::check(p3, 64)
                  + Main::check(p4, 256)
                  + Main::check(Arc::payload(a1), 32)
                  + Main::check(Arc::payload(a2), 256);
                Arc::release_strong(a1);
                Arc::release_strong(a2);
                Heap::free(p2);
                Heap::free(p3);
                Heap::free(p4);
                var p5 = Heap::alloc(24, 128, 0);
                var ok2 = ok + Main::check(p5, 128);
                Heap::free(p1);
                Heap::free(p5);
                ok2
            """)
        self.assertEqual(execute(compile_text(aligned)), "7")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_places_and_raw_self(self) -> None:
        declarations = textwrap.dedent("""\
            struct Point { x: Int32, y: Int32 }
              def shift(&self, dx: Int32) = self.x = self.x + dx
              def move_raw(*self, dx: Int32, dy: Int32) noa =
                self.x = self.x + dx;
                self.y = self.y + dy
              def move_and_sum(*self, dx: Int32, dy: Int32) -> Int32 =
                self.x = self.x + dx;
                self.y = self.y + dy;
                self.x + self.y
            struct Line { start: Point, end: Point }
            struct Marker
              def touch(*self) -> Int32 = 42
            struct Boxed { arr: [2]Point }
            struct Node { value: Int32, next: Option<&Node> }
            trait Inc =
              def inc(*self)
              def inc_twice(*self) =
                self.inc();
                self.inc()
            impl Int32: Inc =
              def inc(*self) = *self = *self + 1
            impl Point: Inc =
              def inc(*self) =
                self.x = self.x + 1;
                self.y = self.y + 1
            struct Helpers
              def make_val(x: Int32, y: Int32) -> Point = Point { x = x, y = y }
              def make_ptr(x: Int32, y: Int32) -> &Point = &Point { x = x, y = y }
              def make_arr() -> [2]Int32 = [10, 20]
              def noa_shift(x: Int32, y: Int32) noa -> Int32 =
                var p = Point { x = x, y = y };
                p.move_raw(3, 4);
                p.x + p.y
              def bump_param(n: Int32) -> Int32 =
                n.inc();
                n
              def twice<T: Inc>(x: T) -> T =
                x.inc_twice();
                x
              def twice_raw<T: Inc>(x: *T) = x.inc_twice()
            """)
        cases = {
            # Parenthesized places and computed pointer/span places.
            'var n = 1; (n) = 10; var p = &2; (*p) = 20; var pt = Point { x = 1, y = 2 }; (pt.x) = 30; var a = [1, 2]; ((a)[0]) = 40; show(fmt("{} {} {} {}", n, *p, pt.x, a[0]))': "10 20 30 40\n",
            'var p1 = &Point { x = 1, y = 2 }; var p2 = &Point { x = 3, y = 4 }; (if false then p1 else p2).x = 99; show(fmt("{} {}", p1.x, p2.x))': "1 99\n",
            'var a = [1, 2, 3]; a.span()[1] = 22; var s = a.span(); s.subspan(1, 2)[1] = 33; show(fmt("{} {} {}", a[0], a[1], a[2]))': "1 22 33\n",
            # Rvalue field and array reads still work (and drop temporaries cleanly).
            "show(Point { x = 10, y = 20 }.y)": "20\n",
            "show(Helpers::make_val(3, 4).x)": "3\n",
            "show([10, 20, 30][2])": "30\n",
            "show(Helpers::make_arr()[1])": "20\n",
            "show((if true then Point { x = 1, y = 2 } else Point { x = 3, y = 4 }).x)": "1\n",
            "show(Node { value = 7, next = Option::Some { value = &Node { value = 8, next = Option::None } } }.value)": "7\n",
            "show(*([&10, &20][1]))": "20\n",
            # `*self` mutates locals, fields, arrays, spans, `&T`, temporary `&T`, and `*T`.
            'var p = Point { x = 1, y = 2 }; p.move_raw(3, 4); show(fmt("{} {}", p.x, p.y))': "4 6\n",
            'var l = Line { start = Point { x = 0, y = 0 }, end = Point { x = 1, y = 2 } }; l.end.move_raw(5, 6); show(fmt("{} {}", l.end.x, l.end.y))': "6 8\n",
            'var b = Boxed { arr = [Point { x = 1, y = 2 }, Point { x = 3, y = 4 }] }; b.arr[1].move_raw(10, 20); show(fmt("{} {}", b.arr[1].x, b.arr[1].y))': "13 24\n",
            'var a = [Point { x = 1, y = 2 }]; var s = a.span(); s[0].move_raw(5, 5); show(fmt("{} {}", a[0].x, a[0].y))': "6 7\n",
            'var p = &Point { x = 1, y = 2 }; p.move_raw(3, 4); show(fmt("{} {}", p.x, p.y))': "4 6\n",
            "show(Helpers::make_ptr(3, 4).move_and_sum(2, 1))": "10\n",
            'var p = &Point { x = 1, y = 2 }; var r = p.raw(); r.move_raw(10, 20); (*r).move_raw(1, 2); show(fmt("{} {}", p.x, p.y))': "12 24\n",
            'var l = &Line { start = Point { x = 0, y = 0 }, end = Point { x = 1, y = 2 } }; var r = l.raw(); r.end.move_raw(5, 6); show(fmt("{} {}", l.end.x, l.end.y))': "6 8\n",
            # `*self` on scalar locals/params, both addressed and escaped, generics, traits, and zero-sized structs.
            "var n = 5; n.inc(); Inc::inc(n); show(n)": "7\n",
            "show(Helpers::bump_param(10))": "11\n",
            'var n = 5; var p = &n; n.inc(); show(fmt("{} {}", n, *p))': "6 6\n",
            'var p = Helpers::twice(Point { x = 1, y = 2 }); show(fmt("{} {} {}", Helpers::twice(10), p.x, p.y))': "12 3 4\n",
            'var n = &10; Helpers::twice_raw(n.raw()); var p = &Point { x = 1, y = 2 }; Helpers::twice_raw(p.raw()); show(fmt("{} {} {}", *n, p.x, p.y))': "12 3 4\n",
            "var m = Marker {}; show(m.touch())": "42\n",
            # `*self` works inside `noa` on stack locals with zero heap allocation.
            "show(Helpers::noa_shift(1, 2))": "10\n",
            # `&self` accepts rvalues by boxing them onto ARC, freeing with zero leaks.
            "var p = Point { x = 1, y = 2 }; p.shift(3); Point { x = 10, y = 20 }.shift(5); Helpers::make_val(1, 2).shift(4); show(p.x)": "4\n",
            # Early `break` inside `&(...)` or `&a[...]` leaks nothing.
            "var i = 0; loop (var _ = &(if i == 0 then break else 42); i = i + 1); show(i)": "0\n",
            "var a = [1, 2, 3]; var _ = &a; var i = 0; loop (var _ = &a[if i == 0 then break else 0]; i = i + 1); show(i)": "0\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)

        # Verify `*self` on a local puts it in `addressed`, NOT `escaped` (no ARC promotion).
        raw_program = main_program(
            "var p = Point { x = 1, y = 2 }; p.move_raw(3, 4); show(p.x)",
            declarations,
        )
        elaborated = tir.elaborate(
            parser.Parser().program_from_file("main", parse(raw_program)), "Main"
        )
        self.assertEqual(elaborated.entry.escaped, frozenset())
        self.assertTrue(elaborated.entry.addressed)

        failures = {
            # Non-place writes are rejected instead of mutating temporaries.
            "Point { x = 1, y = 2 }.x = 5": "not-assignable",
            "Helpers::make_val(1, 2).x = 5": "not-assignable",
            "[1, 2, 3][0] = 99": "not-assignable",
            "Helpers::make_arr()[0] = 99": "not-assignable",
            "var p1 = Point { x = 1, y = 2 }; var p2 = Point { x = 3, y = 4 }; (if true then p1 else p2).x = 5": "not-assignable",
            "var a = [1, 2]; var b = [3, 4]; (if true then a else b)[0] = 9": "not-assignable",
            "var x = 1; (var y = 2; x) = 3": "not-assignable",
            "var x = 1; ((); x) = 3": "not-assignable",
            "() = ()": "not-assignable",
            # `*self` rejects rvalues; `&self` rejects raw pointers.
            "Point { x = 1, y = 2 }.move_raw(1, 1)": "not-assignable",
            "Helpers::make_val(1, 2).move_raw(1, 1)": "not-assignable",
            "var p = &Point { x = 1, y = 2 }; var r = p.raw(); r.shift(1)": "receiver-mismatch",
            "var p = &Point { x = 1, y = 2 }; var r = p.raw(); (*r).shift(1)": "receiver-mismatch",
            "var l = &Line { start = Point { x = 0, y = 0 }, end = Point { x = 1, y = 2 } }; var r = l.raw(); r.end.shift(1)": "receiver-mismatch",
            # Converting a raw pointer place `*T` to `&T` or `[]T` is an error.
            "var p = &1; var r = p.raw(); var q = &(*r); ()": "invalid-conversion",
            "var p = &Point { x = 1, y = 2 }; var r = p.raw(); var q = &r.x; ()": "invalid-conversion",
            "var b = &Boxed { arr = [Point { x = 1, y = 2 }, Point { x = 3, y = 4 }] }; var r = b.raw(); var q = &r.arr[0]; ()": "invalid-conversion",
            "var a = &[1, 2, 3]; var r = a.raw(); var s = r.span(); ()": "invalid-conversion",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

        # Taking `&r` (address of local holding `*T`) and `&p.x` through `*(&Point)` remain valid.
        raw_ok = (
            "var p = &42; var r = p.raw(); var rr: &*Int32 = &r; show(**rr)",
            "var p = &Point { x = 7, y = 8 }; var pp = &p; var rp = pp.raw(); var x = &rp.x; show(*x)",
        )
        for body, expected in zip(raw_ok, ("42\n", "7\n"), strict=True):
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)

        # Bare field in parentheses, `*self` calling `&self`, and trait self-kind mismatches.
        bad_decls = (
            (
                "struct P { x: Int32 } def reset(self) = (x) = 0",
                "missing-symbol",
            ),
            (
                "struct P { x: Int32 } def a(&self) = self.x = 1 def b(*self) = self.a()",
                "receiver-mismatch",
            ),
            (
                "trait Tr = def f(*self) struct S impl S: Tr = def f(&self) = ()",
                "signature-mismatch",
            ),
            (
                "trait Tr = def f(*self) struct S impl S: Tr = def f(self) = ()",
                "signature-mismatch",
            ),
            (
                "trait Tr = def f(&self) struct S impl S: Tr = def f(*self) = ()",
                "signature-mismatch",
            ),
        )
        for decl, id_ in bad_decls:
            with self.subTest(decl=decl), self.assertRaises(UserError) as raised:
                compile_text(main_program("()", decl))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_extern_structs_and_jspi(self) -> None:
        # Diagnostics: extern structs cannot be constructed, derived, destructured,
        # or returned from `noa` extern methods.
        base = "struct extern Handle\n"
        failures = {
            "struct Main def main() = Handle {}": "extern-struct-construction",
            "derive(PartialEq) struct extern Bad struct Main def main() = ()": "not-derivable",
            'struct extern H\n  extern def make() -> H from "h_make"\nstruct Main def main() = var H {} = H::make(); ()': "pattern-mismatch",
            'struct extern H\n  extern def make() noa -> H from "h_make"\nstruct Main def main() = ()': "noa-violation",
            'struct extern H\n  extern def maybe() noa -> Option<H> from "h_maybe"\nstruct Main def main() = ()': "noa-violation",
        }
        for source_text, expected_id in failures.items():
            full = base + source_text if "struct Main" in source_text else source_text
            with (
                self.subTest(source=source_text),
                self.assertRaises(UserError) as raised,
            ):
                compile_text(full)
            self.assertEqual(raised.exception.id, expected_id)

        # End-to-end execution: prototype-bound methods, Option<ExternStruct>,
        # storage inside structs/arrays/generics, slot recycling over a loop,
        # JSPI async creation, and zero leaks.
        program = textwrap.dedent("""\
            struct extern Counter
              extern def create(initial: Int32) -> Counter from "counter__create"
              extern def create_async(initial: Int32) -> Counter from "counter__create_async"
              extern def maybe(flag: Bool, initial: Int32) -> Option<Counter> from "counter__maybe"
              extern def read_opt(c: Option<Counter>) noa -> Int32 from "counter__read_opt"
              extern def add(self, delta: Int32) noa from "counter__add"
              extern def value(self) noa -> Int32 from "counter__value"
              def add_twice(self, delta: Int32) noa =
                self.add(delta);
                self.add(delta)

            struct Pair { first: Counter, second: Counter }

            struct Util
              def id<T>(x: T) -> T = x

            struct Main
              def main() -> Int32 =
                var c = Counter::create_async(10);
                c.add_twice(5);
                var c2 = Util::id<Counter>(c);
                var p = Pair { first = c2, second = Counter::create(7) };
                p.second.add(3);
                var from_some = match Counter::maybe(true, 100) with
                  | Option::Some { value } -> value.value()
                  | Option::None -> -1;
                var from_none = match Counter::maybe(false, 999) with
                  | Option::Some { value } -> value.value()
                  | Option::None -> 4;
                var opt_some = Counter::read_opt(Option::Some { value = Counter::create(30) });
                var opt_none = Counter::read_opt(Option::None);
                var i = 0;
                var sum = 0;
                while i < 64 do
                ( var tmp = Counter::create(i);
                  tmp.add(1);
                  sum = sum + tmp.value();
                  i = i + 1 );
                p.first.value() + p.second.value() + from_some + from_none + opt_some + opt_none + sum
            """)
        assert CC is not None
        host_c_code = textwrap.dedent("""\
            #include <inttypes.h>
            #include <stdio.h>
            #include <stdlib.h>
            #include "extern.h"

            typedef struct { int32_t n; } Counter;
            static int live_counters = 0;

            static void release_counter(void *p) {
                live_counters -= 1;
                free(p);
            }

            VoluteHostRef counter__create(uint32_t initial) {
                Counter *c = (Counter *)malloc(sizeof *c);
                c->n = (int32_t)initial;
                live_counters += 1;
                return (VoluteHostRef){c, release_counter};
            }

            VoluteHostRef counter__create_async(uint32_t initial) {
                return counter__create(initial);
            }

            VoluteHostRef counter__maybe(uint32_t flag, uint32_t initial) {
                if (!flag) return (VoluteHostRef){NULL, NULL};
                return counter__create(initial);
            }

            uint32_t counter__read_opt(void *c) {
                if (!c) return (uint32_t)(int32_t)-7;
                return (uint32_t)((Counter *)c)->n;
            }

            void counter__add(void *c, uint32_t delta) {
                ((Counter *)c)->n += (int32_t)delta;
            }

            uint32_t counter__value(void *c) {
                return (uint32_t)((Counter *)c)->n;
            }

            int main(void) {
                int32_t out = (int32_t)volute_main();
                size_t leaks = volute_report_leaks();
                if (leaks != 0 || live_counters != 0) {
                    fprintf(stderr, "leaks=%zu live=%d\\n", leaks, live_counters);
                    return 2;
                }
                printf("%" PRId32 "\\n", out);
                return 0;
            }
            """)
        compiled = compile_text(program)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "extern"
            bundle = dist.build(compiled, out, "native", emit_only=True)
            host_c = Path(directory) / "host.c"
            host_c.write_text(host_c_code, encoding="utf-8")
            exe = Path(directory) / "extern_test"
            rt = dist.runtime_dir()
            subprocess.run(
                (
                    CC,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{directory}",
                    f"-I{rt}",
                    str(bundle.c_source),
                    str(rt / "volute_runtime_core.c"),
                    str(rt / "volute_runtime_native.c"),
                    str(host_c),
                    "-lm",
                    "-o",
                    str(exe),
                ),
                capture_output=True,
                text=True,
                check=True,
            )
            result = subprocess.run(
                (str(exe),), capture_output=True, text=True, check=True
            )
            # 20 + 10 + 100 + 4 + 30 - 7 + sum(1..64 = 2080) = 2237
            self.assertEqual(result.stdout.strip(), "2237")
            self.assertEqual(result.stderr, "")

        # Leaked extern struct inside a cyclic ARC node is reported by its type name.
        leaked = textwrap.dedent("""\
            struct extern Counter
              extern def create(initial: Int32) -> Counter from "counter__create"
            struct Node { item: Counter, next: Option<&Node> }
            struct Main
              def main() =
                var n = &Node { item = Counter::create(1), next = Option::None };
                n.next = Option::Some { value = n };
                ()
            """)
        leaked_prog = compile_text(leaked)
        with tempfile.TemporaryDirectory() as directory:
            host_c = Path(directory) / "leak_host.c"
            host_c.write_text(
                textwrap.dedent("""\
                    #include <stdlib.h>
                    #include "volute_runtime.h"
                    VoluteHostRef counter__create(uint32_t initial) {
                        int *p = (int *)malloc(sizeof *p);
                        *p = (int)initial;
                        return (VoluteHostRef){p, free};
                    }
                    """),
                encoding="utf-8",
            )
            bundle = dist.build(
                leaked_prog,
                Path(directory) / "leak",
                "native",
                extra_sources=(host_c,),
            )
            result = subprocess.run(
                (str(bundle.entry),), capture_output=True, text=True, check=True
            )
            self.assertIn("main.Node", result.stderr)
            self.assertIn("main.Counter", result.stderr)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_operator_overloading(self) -> None:
        declarations = textwrap.dedent("""\
            derive(PartialEq, Eq)
            struct Vec2 { x: Int32, y: Int32 }
            impl Vec2: Display =
              def display(self) -> Text = fmt("({}, {})", self.x, self.y)
            impl Vec2: Add =
              def add(self, other: Vec2) noa -> Vec2 =
                Vec2 { x = self.x + other.x, y = self.y + other.y }
            impl Vec2: Sub =
              def sub(self, other: Vec2) noa -> Vec2 =
                Vec2 { x = self.x - other.x, y = self.y - other.y }
            impl Vec2: Mul =
              def mul(self, other: Vec2) noa -> Vec2 =
                Vec2 { x = self.x * other.x, y = self.y * other.y }
            impl Vec2: Div =
              def div(self, other: Vec2) noa -> Vec2 =
                Vec2 { x = self.x / other.x, y = self.y / other.y }
            impl Vec2: Rem =
              def rem(self, other: Vec2) noa -> Vec2 =
                Vec2 { x = self.x % other.x, y = self.y % other.y }
            impl Vec2: Neg =
              def neg(self) noa -> Vec2 =
                Vec2 { x = -self.x, y = -self.y }
            derive(PartialEq, Eq)
            struct Bits { raw: UInt32 }
            impl Bits: BitAnd =
              def bit_and(self, other: Bits) noa -> Bits = Bits { raw = self.raw & other.raw }
            impl Bits: BitOr =
              def bit_or(self, other: Bits) noa -> Bits = Bits { raw = self.raw | other.raw }
            impl Bits: BitXor =
              def bit_xor(self, other: Bits) noa -> Bits = Bits { raw = self.raw ^ other.raw }
            impl Bits: BitNot =
              def bit_not(self) noa -> Bits = Bits { raw = ~self.raw }
            impl Bits: Shl =
              def shl(self, other: Bits) noa -> Bits = Bits { raw = self.raw << other.raw }
            impl Bits: Shr =
              def shr(self, other: Bits) noa -> Bits = Bits { raw = self.raw >> other.raw }
            struct Flag { on: Bool }
            impl Flag: Not =
              def not(self) noa -> Flag = Flag { on = !self.on }
            derive(PartialEq, Eq)
            struct Score { value: Int32 }
            impl Score: PartialOrd =
              def lt(self, other: Score) noa -> Bool = self.value < other.value
            impl Score: Ord
            struct Ops
              def add_twice<T: Add>(a: T, b: T) -> T = a + b + b
              def clamp<T: PartialOrd>(x: T, lo: T, hi: T) -> T =
                if x < lo then lo else if x > hi then hi else x
              def sum_noa(a: Vec2, b: Vec2) noa -> Vec2 = a + -b
            """)
        cases = {
            "var a = Vec2 { x = 6, y = 10 }; var b = Vec2 { x = 2, y = 3 }; show(a + b); show(a - b); show(a * b); show(a / b); show(a % b); show(-b)": "(8, 13)\n(4, 7)\n(12, 30)\n(3, 3)\n(0, 1)\n(-2, -3)\n",
            "var a = Bits { raw = 6 }; var b = Bits { raw = 3 }; var s = Bits { raw = 1 }; show((a | b).raw); show((a & b).raw); show((a ^ b).raw); show((a << s).raw); show((a >> s).raw); show((~Bits { raw = 0 }).raw)": "7\n2\n5\n12\n3\n4294967295\n",
            "var f = Flag { on = true }; show((!f).on)": "false\n",
            "var a = Score { value = 3 }; var b = Score { value = 5 }; show(a < b); show(a <= a); show(b > a); show(a >= b)": "true\ntrue\ntrue\nfalse\n",
            # Primitives and user types both satisfy operator bounds in generic code.
            "show(Ops::add_twice(1, 2)); show(Ops::add_twice(Vec2 { x = 1, y = 2 }, Vec2 { x = 3, y = 4 }))": "5\n(7, 10)\n",
            "show(Ops::clamp(10, 0, 5)); show(Ops::clamp(Score { value = 1 }, Score { value = 2 }, Score { value = 9 }).value)": "5\n2\n",
            # Concrete `noa` operator impls work inside `noa` functions.
            "show(Ops::sum_noa(Vec2 { x = 5, y = 7 }, Vec2 { x = 2, y = 3 }))": "(3, 4)\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        # Missing operator trait reports `unsatisfied-bound`, and mismatched RHS reports `type-mismatch`.
        failures = {
            "var f = Flag { on = true }; var _ = f + f; ()": "unsatisfied-bound",
            "var f = Flag { on = true }; var _ = -f; ()": "unsatisfied-bound",
            "var a = Vec2 { x = 1, y = 2 }; var _ = a + 1; ()": "type-mismatch",
            "var a = Vec2 { x = 1, y = 2 }; var _ = a < a; ()": "unsatisfied-bound",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_c_backend_abi_and_multi_library(self) -> None:
        assert CC is not None
        rt = dist.runtime_dir()

        # 1. Narrow integer and Bool extern returns normalize dirty high bits.
        narrow_prog = compile_text(
            main_program(
                textwrap.dedent("""\
                    var i8 = Narrow::get_i8();
                    var u8 = Narrow::get_u8();
                    var i16 = Narrow::get_i16();
                    var u16 = Narrow::get_u16();
                    var b = Narrow::get_bool();
                    show(fmt("{} {} {} {} {}", i8, u8, i16, u16, b))
                    """),
                textwrap.dedent("""\
                    struct Narrow
                      extern def get_i8() noa -> Int8 from "host_i8"
                      extern def get_u8() noa -> UInt8 from "host_u8"
                      extern def get_i16() noa -> Int16 from "host_i16"
                      extern def get_u16() noa -> UInt16 from "host_u16"
                      extern def get_bool() noa -> Bool from "host_bool"
                    """),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            host = Path(directory) / "narrow_host.c"
            host.write_text(
                textwrap.dedent("""\
                    #include <stdint.h>
                    uint32_t host_i8(void) { return 0x123456FB; }
                    uint32_t host_u8(void) { return 0x123456FA; }
                    uint32_t host_i16(void) { return 0x1234FFFE; }
                    uint32_t host_u16(void) { return 0x1234FFFD; }
                    uint32_t host_bool(void) { return 42; }
                    """),
                encoding="utf-8",
            )
            bundle = dist.build(
                narrow_prog, Path(directory) / "narrow", "native", extra_sources=(host,)
            )
            res = subprocess.run(
                (str(bundle.entry),), capture_output=True, text=True, check=True
            )
            self.assertEqual(res.stdout, "-5 250 -2 65533 true\n")
            self.assertEqual(res.stderr, "")

        # 2. Typed aggregate return (`volute_main_result` + `volute_main_drop_result`)
        #    and strict `-Wall -Wextra -Werror` compilation.
        agg_prog = compile_text('struct Main def main() -> Text = fmt("hello {}", 42)')
        with tempfile.TemporaryDirectory() as directory:
            bundle = dist.build(
                agg_prog, Path(directory) / "agg", "native", emit_only=True
            )
            header_text = bundle.header.read_text()
            self.assertIn("volute_main_result", header_text)
            self.assertIn("volute_main_drop_result", header_text)
            driver = Path(directory) / "driver.c"
            driver.write_text(
                textwrap.dedent("""\
                    #include <stdio.h>
                    #include "agg.h"
                    #include "volute_runtime.h"
                    int main(void) {
                        volute_main_result res;
                        volute_main(&res);
                        volute_runtime__print_utf8((uintptr_t)&res);
                        volute_main_drop_result(&res);
                        return volute_report_leaks() == 0 ? 0 : 2;
                    }
                    """),
                encoding="utf-8",
            )
            exe = Path(directory) / "agg_exe"
            subprocess.run(
                (
                    CC,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{directory}",
                    f"-I{rt}",
                    str(bundle.c_source),
                    str(rt / "volute_runtime_core.c"),
                    str(rt / "volute_runtime_native.c"),
                    str(driver),
                    "-lm",
                    "-o",
                    str(exe),
                ),
                capture_output=True,
                text=True,
                check=True,
            )
            res = subprocess.run(
                (str(exe),), capture_output=True, text=True, check=True
            )
            self.assertEqual(res.stdout, "hello 42")
            self.assertEqual(res.stderr, "")

        # 3. Linking two Volute C translation units together shares `volute_runtime_core.c`
        #    without duplicate symbols.
        lib_prog = compile_text("struct Main def main() -> Int32 = 10 + 20")
        lib_fn = mir.Function(
            name=lib_prog.functions[0].name,
            param_locals=lib_prog.functions[0].param_locals,
            result_scalar=lib_prog.functions[0].result_scalar,
            ret_slot=lib_prog.functions[0].ret_slot,
            locals=lib_prog.functions[0].locals,
            body=lib_prog.functions[0].body,
            export="volute_lib_thirty",
        )
        lib_unit = mir.Program(
            functions=(lib_fn, *lib_prog.functions[1:]),
            intrinsics=lib_prog.intrinsics,
            externs=lib_prog.externs,
            type_names=lib_prog.type_names,
            arch=lib_prog.arch,
        )
        app_prog = compile_text(
            main_program(
                "show(Lib::thirty() + 12)",
                'struct Lib extern def thirty() noa -> Int32 from "volute_lib_thirty"',
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            lib_bundle = dist.build(
                lib_unit, Path(directory) / "lib", "native", emit_only=True
            )
            app_bundle = dist.build(
                app_prog,
                Path(directory) / "app",
                "native",
                extra_sources=(lib_bundle.c_source,),
            )
            res = subprocess.run(
                (str(app_bundle.entry),), capture_output=True, text=True, check=True
            )
            self.assertEqual(res.stdout, "42\n")
            self.assertEqual(res.stderr, "")

        # 4. Reserved C link names are rejected cleanly.
        for bad_name in ("main", "volute_main", "vl_alloc", "foo_result", "int"):
            with (
                self.subTest(bad_name=bad_name),
                self.assertRaises(UserError) as raised,
            ):
                prog = compile_text(
                    f'struct E extern def f() from "{bad_name}" struct Main def main() = E::f()'
                )
                with tempfile.TemporaryDirectory() as directory:
                    dist.build(prog, Path(directory) / "bad", "native", emit_only=True)
            self.assertEqual(raised.exception.id, "extern-signature")

        # 5. Hello World compiles cleanly under -Wall -Wextra -Werror (zero unused warnings).
        hello = Path(__file__).resolve().parents[1] / "examples/hello_world.volute"
        hello_prog = mir.lower(
            tir.elaborate(
                parser.Parser().parse_program(hello, hello.parent), "HelloWorld"
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            hb = dist.build(
                hello_prog, Path(directory) / "hello", "native", emit_only=True
            )
            hello_exe = Path(directory) / "hello_strict"
            subprocess.run(
                (
                    CC,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{rt}",
                    str(hb.c_source),
                    str(rt / "volute_runtime_core.c"),
                    str(rt / "volute_runtime_native.c"),
                    str(rt / "volute_main.c"),
                    "-lm",
                    "-o",
                    str(hello_exe),
                ),
                capture_output=True,
                text=True,
                check=True,
            )
            res = subprocess.run(
                (str(hello_exe),), capture_output=True, text=True, check=True
            )
            self.assertEqual(res.stdout, "Hello, world!\n")
            self.assertEqual(res.stderr, "")

        # 6. CLI `--link` links an external C host adapter end-to-end.
        with tempfile.TemporaryDirectory() as directory:
            vol_file = Path(directory) / "app.volute"
            vol_file.write_text(
                main_program(
                    "show(Host::answer())",
                    'struct Host extern def answer() noa -> Int32 from "cli_host_answer"',
                ),
                encoding="utf-8",
            )
            adapter = Path(directory) / "adapter.c"
            adapter.write_text(
                "#include <stdint.h>\nuint32_t cli_host_answer(void) { return 77u; }\n",
                encoding="utf-8",
            )
            built = subprocess.run(
                (
                    sys.executable,
                    "-m",
                    "volute.cli",
                    "build",
                    str(vol_file),
                    "Main",
                    "--link",
                    str(adapter),
                ),
                cwd=directory,
                capture_output=True,
                text=True,
                check=True,
            )
            res = subprocess.run(
                (built.stdout.strip(),),
                cwd=directory,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(res.stdout, "77\n")
            self.assertEqual(res.stderr, "")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_span_alloc(self) -> None:
        self.assertEqual(
            run(
                main_program(
                    textwrap.dedent(
                        """
                        var n: USize = 4;
                        var xs = Span::alloc<Int32>(n, 7);
                        xs[1] = 20;
                        xs[3] = 99;
                        show(xs.len());
                        show(xs[0]);
                        show(xs[1]);
                        show(xs[2]);
                        show(xs[3]);
                        var sub = xs.subspan(1, 2);
                        show(sub.len());
                        show(sub[0]);
                        show(sub[1]);
                        var fs = Span::alloc(3, Float32(1.5));
                        fs[2] = Float32(4.25);
                        show(fs[0]);
                        show(fs[2]);
                        var pts = Span::alloc(2, Point { x = 3, y = 4 });
                        pts[1].x = 10;
                        show(pts[0].x);
                        show(pts[1].x);
                        show(pts[1].y);
                        var other = Span::alloc(2, Point { x = 3, y = 4 });
                        show(pts == other);
                        other[1].x = 10;
                        show(pts == other);
                        var empty = Span::alloc<Int32>(0, 42);
                        show(empty.len());
                        var units = Span::alloc<Unit>(5, ());
                        show(units.len());
                        var markers = Span::alloc(6, Marker {});
                        show(markers.len())
                        """
                    ).lstrip(),
                    declarations=textwrap.dedent(
                        """
                        derive(PartialEq, Eq)
                        struct Point { x: Int32, y: Int32 }
                        struct Marker
                        """
                    ).lstrip(),
                )
            ),
            "4\n7\n20\n7\n99\n2\n20\n7\n1.5\n4.25\n3\n10\n4\nfalse\ntrue\n0\n5\n6\n",
        )
        # ARC-bearing elements (Text, &T, nested []T) retain on fill, drop old on
        # overwrite, and free every element when the last span / subspan drops.
        self.assertEqual(
            run(
                main_program(
                    textwrap.dedent(
                        """
                        var kept =
                        ( var words = Span::alloc(3, "hi".concat("!"));
                          words[1] = "bye".concat("?");
                          show(words[0]);
                          show(words[1]);
                          show(words[2]);
                          words.subspan(1, 2) );
                        show(kept.len());
                        show(kept[0]);
                        show(kept[1]);
                        var nodes =
                        ( var n = Node { value = 11, label = "root".concat("") };
                          var s = Span::alloc(3, &n);
                          s[2] = &Node { value = 22, label = "leaf".concat("") };
                          s );
                        show(nodes[0].value);
                        show(nodes[1].label);
                        show(nodes[2].value);
                        show(nodes[2].label);
                        var grid = Span::alloc(2, Span::alloc<Int32>(3, 5));
                        grid[1] = Span::alloc<Int32>(2, 9);
                        show(grid[0].len());
                        show(grid[0][2]);
                        show(grid[1].len());
                        show(grid[1][1]);
                        var zero_arc = Span::alloc<Text>(0, "unused".concat("!"));
                        show(zero_arc.len())
                        """
                    ).lstrip(),
                    declarations="struct Node { value: Int32, label: Text }",
                )
            ),
            "hi!\nbye?\nhi!\n2\nbye?\nhi!\n11\nroot\n22\nleaf\n3\n5\n2\n9\n0\n",
        )
        # Span::alloc with 8-byte aligned ARC elements (prefix padding) and Arc::alloc
        # with align > 16 both preserve alignment and free cleanly.
        self.assertEqual(
            run(
                main_program(
                    textwrap.dedent(
                        """
                        var items = Span::alloc(3, Wide { big = 10000000000, tag = "ok".concat("") });
                        items[1].big = 20000000000;
                        show(items.raw().addr() % 8);
                        show(items[0].big);
                        show(items[1].big);
                        show(items[2].tag);
                        var c32 = Arc::alloc(40, 32, 0, 0);
                        show(Arc::payload(c32) % 32);
                        Arc::release_strong(c32);
                        var c256 = Arc::alloc(64, 256, 0, 0);
                        show(Arc::payload(c256) % 256);
                        Arc::release_strong(c256)
                        """
                    ).lstrip(),
                    declarations=textwrap.dedent(
                        """
                        import { prelude.arc { Arc } }
                        struct Wide { big: Int64, tag: Text }
                        """
                    ).lstrip(),
                )
            ),
            "0\n10000000000\n20000000000\nok\n0\n0\n",
        )
        # Overflow traps instead of wrapping allocation size.
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "var s = Span::alloc<Int64>(1152921504606846976, 0); show(s.len())"
                )
            )
        # Span::alloc allocates on the heap and is rejected inside `noa`.
        with self.assertRaises(UserError) as raised:
            compile_text(
                "struct Main def bad() noa -> []Int32 = Span::alloc(4, 0) def main() = ()"
            )
        self.assertEqual(raised.exception.id, "noa-violation")

    def test_mir_verifier(self) -> None:
        span_layout = mir.Layout(12, 4, None, arc=mir.ArcWord(8))
        bool_layout = mir.Layout(1, 1, "i32", prim="Bool")
        usize_layout = mir.Layout(4, 4, "i32", prim="USize")
        owned_slot = mir.LocalDecl(0, "s", "slot", span_layout)
        flag = mir.LocalDecl(1, "cond", "scalar", bool_layout)
        length = mir.LocalDecl(2, "len", "scalar", usize_layout)
        make_zero = (mir.ConstScalar(2, 0), mir.MakeFatPtr(0, None, None, 2))
        cases: tuple[tuple[str, mir.Function, str], ...] = (
            (
                "leak-on-return",
                mir.Function(
                    "leak",
                    (owned_slot, flag, length),
                    (),
                    None,
                    None,
                    (*make_zero, mir.Return(None)),
                ),
                "leaked owned locals on return",
            ),
            (
                "double-drop",
                mir.Function(
                    "double_drop",
                    (owned_slot, flag, length),
                    (),
                    None,
                    None,
                    (
                        *make_zero,
                        mir.Drop(0),
                        mir.Drop(0),
                        mir.Return(None),
                    ),
                ),
                "use/drop of unowned local",
            ),
            (
                "overwrite-owned",
                mir.Function(
                    "overwrite",
                    (owned_slot, flag, length),
                    (),
                    None,
                    None,
                    (
                        *make_zero,
                        *make_zero,
                        mir.Drop(0),
                        mir.Return(None),
                    ),
                ),
                "overwriting owned local",
            ),
            (
                "branch-mismatch",
                mir.Function(
                    "branch_mismatch",
                    (owned_slot, flag, length),
                    (1,),
                    None,
                    None,
                    (
                        mir.If(1, make_zero, ()),
                        mir.Return(None),
                    ),
                ),
                "branch ownership mismatch",
            ),
            (
                "break-leaks-loop-local",
                mir.Function(
                    "break_leak",
                    (owned_slot, flag, length),
                    (),
                    None,
                    None,
                    (
                        mir.Loop(0, (*make_zero, mir.Break(0))),
                        mir.Return(None),
                    ),
                ),
                "break 0 ownership mismatch",
            ),
        )
        for label, fn, expected in cases:
            with self.subTest(case=label), self.assertRaises(InternalError) as raised:
                mir.verify(mir.Program((fn,), (), (), ()))
            self.assertIn(expected, str(raised.exception))

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_pointer_widths_and_native_arch(self) -> None:
        sizes_prog = textwrap.dedent("""\
            import { prelude.heap { Mem } }
            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"
            struct Main
              def main() =
                Print::print(
                  fmt(
                    "{} {} {} {}\\n",
                    Mem::size_of<USize>(),
                    Mem::size_of<*Int32>(),
                    Mem::size_of<&Int32>(),
                    Mem::size_of<[]Int32>(),
                  )
                )
            """)
        c32 = c.emit(compile_text(sizes_prog, "wasm32")).source
        self.assertIn("sizeof(uintptr_t) == 4", c32)
        c64 = c.emit(compile_text(sizes_prog, "wasm64")).source
        self.assertIn("sizeof(uintptr_t) == 8", c64)
        self.assertEqual(run(sizes_prog), "8 8 16 24\n")

        wide_literal = main_program("var big: USize = 5000000000; show(big + 7)")
        with self.assertRaises(UserError) as raised:
            compile_text(wide_literal, "wasm32")
        self.assertEqual(raised.exception.id, "literal-out-of-range")
        self.assertEqual(run(wide_literal), "5000000007\n")

        declarations = textwrap.dedent("""\
            import { prelude.heap { Heap } }
            struct Point { x: Int32, y: Int32 }
              def shift(*self, dx: Int32) noa = self.x = self.x + dx
              def double_y(&self) = self.y = self.y * 2
            struct Node { value: Int32, next: Option<&Node> }
            """)
        body = textwrap.dedent("""\
            var p = Point { x = 3, y = 4 };
            p.shift(2);
            p.double_y();
            var py = &p.y;
            var w = py.downgrade();
            var up = match w.upgrade() with | Option::Some { value } -> *value | Option::None -> -1;
            var a = [10, 20, 30, 40];
            var s = a.span().subspan(1, 2);
            var r = s.raw();
            *(r.offset(1)) = 99;
            var const_u: [3]USize = [5000000001, 5000000002, 5000000003];
            var dyn_nums = Span::alloc<Int32>(4, 7);
            dyn_nums[2] = 11;
            var dyn_arc = Span::alloc<Text>(3, fmt("n={}", 42));
            var f32: Float32 = 0.1;
            var f64: Float64 = 1.5;
            var big = Heap::alloc(70000, 64, 0);
            var aligned = (big & 63) == 0;
            Heap::free(big);
            show(fmt("{} {} {} {} {} {} {} {} {} {} {}", p.x, p.y, up, s[0], a[2], const_u[1], dyn_nums[2], dyn_arc[1], f32, f64, aligned))
            """)
        self.assertEqual(
            run(main_program(body, declarations)),
            "5 8 8 20 99 5000000002 11 n=42 0.1 1.5 true\n",
        )

        # Leak reporting decodes heap block headers and type names.
        leaked = main_program(
            "var n = &Node { value = 1, next = Option::None }; n.next = Option::Some { value = n }; ()",
            "struct Node { value: Int32, next: Option<&Node> }",
        )
        stdout, stderr = run_both(leaked)
        self.assertEqual(stdout, "")
        self.assertIn("leak:", stderr)
        self.assertIn("main.Node", stderr)

        # CLI `build` produces a runnable native executable.
        example = Path(__file__).resolve().parents[1] / "examples/shapes.volute"
        built = subprocess.run(
            [sys.executable, "-m", "volute.cli", "build", str(example), "ShapeDemo"],
            capture_output=True,
            text=True,
            check=True,
        )
        result = subprocess.run(
            [built.stdout.strip()],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout, "total area 24\n")
        self.assertEqual(result.stderr, "")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_ufcs_inherent_impls_and_turbofish(self) -> None:
        declarations = textwrap.dedent("""\
            struct Counter { n: Int32 }
              def value(self) -> Int32 = self.n
            impl Counter =
              def bump(&self, delta: Int32) = self.n = self.n + delta
              def scale(*self, factor: Int32) noa = self.n = self.n * factor
              def pick<T>(self, x: T) -> T = x
            struct Box<T> { inner: T }
            for<T>
            impl Box<T> =
              def unwrap(self) -> T = self.inner
              def pair<U>(self, other: U) -> U = other
            """)
        body = textwrap.dedent("""\
            var c = Counter { n = 3 };
            Counter::bump(c, 4);
            Counter::scale(c, 2);
            var v = Counter::value(c);
            var p = Counter::pick::<Int32>(c, 9);
            var b = Box { inner = 5 };
            var u = Box<Int32>::unwrap(b);
            var q = Box<Int32>::pair::<Int32>(b, 11);
            show(fmt("{} {} {} {}", v, p, u, q))
            """)
        self.assertEqual(run(main_program(body, declarations)), "14 9 5 11\n")
        # Duplicate inherent method across inline def and standalone impl is rejected.
        with self.assertRaises(UserError) as raised:
            compile_text(
                "struct S def f() = () impl S = def f() = () struct Main def main() = ()"
            )
        self.assertEqual(raised.exception.id, "duplicate-name")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_parameterized_traits_and_defaults(self) -> None:
        convert_decls = textwrap.dedent("""\
            trait Convert<To> =
              def convert(self) -> To
            impl Int32: Convert<Float32> =
              def convert(self) -> Float32 = Float32(self)
            impl Int32: Convert<Text> =
              def convert(self) -> Text = fmt("int({})", self)
            impl Int32: Convert<Int64> =
              def convert(self) -> Int64 = Int64(self)
            struct Helpers
              def convert_via<A, B: Convert<A>>(b: B) -> A = b.convert()
            """)
        with self.subTest("parameterized_dispatch_and_bound_inference"):
            body = textwrap.dedent("""\
                var f1 = Convert<Float32>::convert(7);
                var f2: Float32 = Convert::convert(8);
                var t1: Text = (9).convert();
                var t2: Text = Convert<Text>::convert(10);
                var p = &11;
                var f3: Float32 = p.convert();
                var c_txt: Text = Helpers::convert_via(12);
                show(fmt("{} {} {} {} {} {}", f1, f2, t1, t2, f3, c_txt))
                """)
            self.assertEqual(
                run(main_program(body, convert_decls)),
                "7 8 int(9) int(10) 11 int(12)\n",
            )

        combine_decls = textwrap.dedent("""\
            trait Combine<Rhs = Self, Out = Self> =
              def combine(self, other: Rhs) -> Out
            struct Vec2 { x: Float32, y: Float32 }
            impl Int32: Combine =
              def combine(self, other: Int32) -> Int32 = self + other
            impl Vec2: Combine<Float32> =
              def combine(self, other: Float32) -> Vec2 =
                Vec2 { x = self.x * other, y = self.y * other }
            impl Vec2: Combine<Vec2, Float32> =
              def combine(self, other: Vec2) -> Float32 =
                self.x * other.x + self.y * other.y
            struct Helpers
              def double_combine<T: Combine>(x: T) -> T = x.combine(x)
              def scale<T: Combine<Float32>>(x: T, s: Float32) -> T = x.combine(s)
            """)
        with self.subTest("trait_defaults_and_explicit_ufcs"):
            body = textwrap.dedent("""\
                var v = Vec2 { x = 2.0, y = 3.0 };
                var scaled = v.combine(4.0);
                var ufcs = Combine<Float32>::combine(v, 3.0);
                var dot = Combine<Vec2, Float32>::combine(v, Vec2 { x = 5.0, y = 6.0 });
                var dc = Helpers::double_combine(21);
                var sc = Helpers::scale(v, 2.0);
                show(fmt("{} {} {} {} {} {} {} {}", scaled.x, scaled.y, ufcs.x, ufcs.y, dot, dc, sc.x, sc.y))
                """)
            self.assertEqual(
                run(main_program(body, combine_decls)),
                "8 12 6 9 28 42 4 6\n",
            )

        super_decls = textwrap.dedent("""\
            trait Base<T> =
              def base(self) -> T
            trait Child<U>: Base<Option<U>> =
              def peek(self) -> Option<U> = self.base()
            struct Holder<T> { value: T }
            for<T>
            impl Holder<T>: Base<Option<T>> =
              def base(self) -> Option<T> = Option::Some { value = self.value }
            for<T>
            impl Holder<T>: Child<T>
            struct Helpers
              def via_child<U, S: Child<U>>(s: S) -> Option<U> = s.peek()
              def via_base<U, S: Child<U>>(s: S) -> Option<U> = s.base()
              def forward_child<V, R: Child<V>>(r: R) -> Option<V> = Helpers::via_child(r)
            """)
        with self.subTest("parameterized_supertraits"):
            body = textwrap.dedent("""\
                var h = Holder { value = 99 };
                var r1 = match Helpers::via_child(h) with | Option::Some { value } -> value | Option::None -> 0;
                var r2 = match Helpers::forward_child(h) with | Option::Some { value } -> value | Option::None -> 0;
                var r3 = match Helpers::via_base(h) with | Option::Some { value } -> value | Option::None -> 0;
                show(fmt("{} {} {}", r1, r2, r3))
                """)
            self.assertEqual(run(main_program(body, super_decls)), "99 99 99\n")

        # Regression: impl bound referencing an already-bound impl parameter
        # (`for<A: Add, B: Convert<A>> impl Holder<A>: Feed<B>`).
        feed_decls = convert_decls + textwrap.dedent("""\
                trait Feed<T> =
                  def feed(self, item: T) -> Int64
                struct Holder<A> { acc: A }
                for<A: Add, B: Convert<A>>
                impl Holder<A>: Feed<B> =
                  def feed(self, item: B) -> Int64 =
                    var _ = self.acc + item.convert();
                    42
                """)
        with self.subTest("cross_formal_impl_bound"):
            body = textwrap.dedent("""\
                var h = Holder<Int64> { acc = 10 };
                var n: Int32 = 5;
                show(h.feed(n))
                """)
            self.assertEqual(run(main_program(body, feed_decls)), "42\n")

        # Regression: expected type propagates to RHS of `1 + (if c then 2 else 3)` and `break`.
        with self.subTest("literal_and_expected_type_propagation"):
            body = textwrap.dedent("""\
                var c = true;
                var x: Int64 = 1 + (if c then 2 else 3);
                var brk = 0;
                loop (var _ = 1 + (break); brk = 1);
                show(fmt("{} {}", x, brk))
                """)
            self.assertEqual(run(main_program(body)), "3 0\n")

    def test_parameterized_trait_diagnostics_and_orphan_rule(self) -> None:
        cases = (
            (
                "trait C<T> = def get(self) -> T\n"
                "impl Int32: C<Int32> = def get(self) -> Int32 = 1\n"
                "impl Int32: C<Bool> = def get(self) -> Bool = true\n"
                "struct Main def main() = var x = (1).get(); ()",
                "ambiguous-method",
            ),
            (
                "trait C<T> = def get(self) -> T\n"
                "for<T> impl Int32: C<T> = def get(self) -> T = loop ()\n"
                "impl Int32: C<Int32> = def get(self) -> Int32 = 1\n"
                "struct Main def main() = ()",
                "overlapping-impls",
            ),
            (
                "trait T<A = Int32, B> struct Main def main() = ()",
                "default-type-parameter",
            ),
            (
                "struct S<T = Int32> { x: T } struct Main def main() = ()",
                "default-type-parameter",
            ),
            (
                "struct Main def f<T = Int32>(x: T) = () def main() = ()",
                "default-type-parameter",
            ),
            (
                "struct Box<T> { x: T } for<T = Int32> impl Box<T> = def f(self) = () struct Main def main() = ()",
                "default-type-parameter",
            ),
            (
                "trait A<T>: B<T> trait B<T>: A<T> struct Main def main() = ()",
                "bound-cycle",
            ),
            (
                "trait A<T> trait B<T>: A<Option<T>> struct S impl S: B<Int32> struct Main def main() = ()",
                "unsatisfied-bound",
            ),
            (
                "trait C<T> = def get(self) -> T\n"
                "impl Int32: C<Int32, Int32> = def get(self) -> Int32 = 1\n"
                "struct Main def main() = ()",
                "type-argument-count",
            ),
            (
                "trait C<T> = def get(self) -> T\n"
                "impl Int32: C<Int32> = def get(self) -> Bool = true\n"
                "struct Main def main() = ()",
                "signature-mismatch",
            ),
            # Explicit `Combine<Float32>::combine` fills `Out = Self` consistently with `T: Combine<Float32>`.
            (
                "trait Combine<Rhs = Self, Out = Self> = def combine(self, r: Rhs) -> Out\n"
                "struct M impl M: Combine<Float32, Float64> = def combine(self, r: Float32) -> Float64 = 1.0\n"
                "struct Main def main() = var _ = Combine<Float32>::combine(M {}, 2.0); ()",
                "unsatisfied-bound",
            ),
        )
        for text, expected_id in cases:
            with self.subTest(expected_id=expected_id, text=text):
                with self.assertRaises(UserError) as raised:
                    compile_text(text)
                self.assertEqual(raised.exception.id, expected_id)

        # Depth-limit error reports depth limit rather than printing a huge nested type cycle.
        with self.assertRaises(UserError) as depth_err:
            compile_text(
                "trait R<T> struct W<T> { x: T } for<A, B: R<W<B>>> impl A: R<B> "
                "struct Main def f<X: R<Int32>>(x: X) = () def main() = Main::f(1)"
            )
        self.assertEqual(depth_err.exception.id, "bound-cycle")
        self.assertIn("depth limit", depth_err.exception.message)

        # Orphan rule (RFC 1023): foreign trait with concrete foreign Self + local arg is allowed,
        # while any type parameter before the local arg is rejected.
        foreign_trait = (
            "export { Foreign } trait Foreign<T> = def tag(self, x: T) -> Int32"
        )
        ok_files = {
            "src/ext.volute": foreign_trait,
            "app/main.volute": """
                import { ext { Foreign } }
                struct Local { n: Int32 }
                impl Int32: Foreign<Local> =
                  def tag(self, x: Local) -> Int32 = self + x.n
                struct Main
                  def main() = var _ = (1).tag(Local { n = 2 }); ()
            """,
        }
        load_program(ok_files)

        bad_orphan_mains = (
            """
                import { ext { Foreign } }
                struct Local
                for<T>
                impl T: Foreign<Local> =
                  def tag(self, x: Local) -> Int32 = 0
                struct Main
                  def main() = ()
            """,
            """
                import { ext { Foreign } }
                struct Local
                for<T>
                impl Option<T>: Foreign<Local> =
                  def tag(self, x: Local) -> Int32 = 0
                struct Main
                  def main() = ()
            """,
        )
        for bad_main in bad_orphan_mains:
            with self.subTest(bad_main=bad_main):
                with self.assertRaises(UserError) as raised:
                    load_program(
                        {"src/ext.volute": foreign_trait, "app/main.volute": bad_main}
                    )
                self.assertEqual(raised.exception.id, "orphan-impl")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_iterator_and_span_iterator(self) -> None:
        declarations = textwrap.dedent("""\
            struct Range { cur: Int32, end: Int32 }

            impl Range: Iterator<Int32> =
              def next(*self) noa -> Option<Int32> =
                if self.cur < self.end then
                ( var v = self.cur;
                  self.cur = v + 1;
                  Option::Some { value = v } )
                else
                  Option::None

            struct Iter
              def sum<I: Iterator<Int32>>(it: I) -> Int32 =
                var total = 0;
                loop (
                  match it.next() with
                    | Option::Some { value } -> (total = total + value)
                    | Option::None -> break
                );
                total

              def count<T, I: Iterator<T>>(it: I) -> Int32 =
                var n = 0;
                loop (
                  match it.next() with
                    | Option::Some -> (n = n + 1)
                    | Option::None -> break
                );
                n

              def first<T, I: Iterator<T>>(it: I) -> Option<T> = it.next()

              def noa_first_int(xs: []Int32) noa -> Int32 =
                var it = xs.iter();
                match it.next() with
                  | Option::Some { value } -> value
                  | Option::None -> -1
            """)
        body = textwrap.dedent("""\
            var nums = [10, 20, 30, 40];
            var s = nums.span();
            var total_span = Iter::sum(s.iter());
            var total_range = Iter::sum(Range { cur = 1, end = 6 });
            var words = ["a", "bb", "ccc"];
            var n_words = Iter::count(words.span().iter());
            var head = match Iter::first(words.span().iter()) with
              | Option::Some { value } -> value
              | Option::None -> "";
            var sub_total = Iter::sum(s.subspan(1, 2).iter());
            var noa_head = Iter::noa_first_int(s);
            var empty: []Int32 = Span::alloc(0, 0);
            var empty_head = Iter::noa_first_int(empty);
            show(fmt("{} {} {} {} {} {} {}", total_span, total_range, n_words, head, sub_total, noa_head, empty_head))
            """)
        self.assertEqual(
            run(main_program(body, declarations)),
            "100 15 3 a 50 10 -1\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_mixed_operand_arithmetic_traits(self) -> None:
        declarations = textwrap.dedent("""\
            struct Vec2 { x: Float32, y: Float32 }

            struct Mat2 { a: Float32, b: Float32, c: Float32, d: Float32 }

            impl Vec2: Add =
              def add(self, other: Vec2) -> Vec2 =
                Vec2 { x = self.x + other.x, y = self.y + other.y }

            impl Vec2: Mul<Float32> =
              def mul(self, other: Float32) -> Vec2 =
                Vec2 { x = self.x * other, y = self.y * other }

            impl Float32: Mul<Vec2, Vec2> =
              def mul(self, other: Vec2) -> Vec2 =
                Vec2 { x = self * other.x, y = self * other.y }

            impl Vec2: Mul<Vec2, Float32> =
              def mul(self, other: Vec2) -> Float32 =
                self.x * other.x + self.y * other.y

            impl Mat2: Mul<Vec2, Vec2> =
              def mul(self, other: Vec2) -> Vec2 =
                Vec2 {
                  x = self.a * other.x + self.b * other.y,
                  y = self.c * other.x + self.d * other.y,
                }

            struct Ops
              def square<T: Mul>(x: T) -> T = x * x
              def fma<A: Mul<B, P>, B, P: Add<C, Out>, C, Out>(a: A, b: B, c: C) -> Out =
                a * b + c
            """)
        body = textwrap.dedent("""\
            var v = Vec2 { x = 2.0, y = 3.0 };
            var u = Vec2 { x = 4.0, y = 5.0 };
            var m = Mat2 { a = 1.0, b = 2.0, c = 3.0, d = 4.0 };
            var r_scale = v * 2.0;
            var r_nested = v * (1.0 + 1.0);
            var l_scale = 3.0 * v;
            var dot: Float32 = v * u;
            var mv = m * v;
            var fma_mv = Ops::fma(m, v, u);
            var fma_int = Ops::fma(3, 4, 5);
            var sq = Ops::square(6);
            var c = true;
            var big: Int64 = (if c then 1 else 2) + 3;
            var flt: Float32 = (if c then 1.0 else 2.0) * 0.5;
            var neg: Int64 = -(if c then 1 else 2);
            show(fmt("{} {} {} {} {} {} {}", r_scale.x, r_scale.y, r_nested.x, r_nested.y, l_scale.x, l_scale.y, dot));
            show(fmt("{} {} {} {} {} {} {} {} {}", mv.x, mv.y, fma_mv.x, fma_mv.y, fma_int, sq, big, flt, neg))
            """)
        self.assertEqual(
            run(main_program(body, declarations)),
            "4 6 4 6 6 9 23\n8 18 12 23 17 36 4 0.5 -1\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_prefix_cfg_selection_and_validation(self) -> None:
        native_arch = vocab.host_arch()
        declarations = textwrap.dedent(f"""\
            cfg(host = native)
            derive(PartialEq)
            struct HostTag {{ code: Int32 }}

            cfg(host = native, arch = {native_arch})
            impl HostTag =
              def bits() -> Int32 = 64

            cfg(host = native, arch = wasm32)
            impl HostTag =
              def bits() -> Int32 = 32

            cfg(host = browser)
            struct HostTag {{ missing: NoSuchType }}
              def absent() -> Text = include_str("does_not_exist.wgsl")

            struct Clock

            cfg(host = native, arch = {native_arch})
            impl Clock =
              def kind() -> Text = "native64"

            cfg(host = native, arch = wasm32)
            impl Clock =
              def kind() -> Text = "native32"

            cfg(host = browser)
            impl Clock =
              extern def kind() -> Text from "browser_kind"
            """)
        body = 'var t = HostTag { code = 7 }; show(fmt("{} {} {}", t == t, HostTag::bits(), Clock::kind()))'
        self.assertEqual(run(main_program(body, declarations)), "true 64 native64\n")

        # Browser config selects the browser extern link name.
        browser_src = main_program(
            "show(Clock::kind())",
            textwrap.dedent("""\
                struct Clock
                cfg(host = native)
                impl Clock =
                  extern def kind() -> Text from "native_kind"
                cfg(host = browser)
                impl Clock =
                  extern def kind() -> Text from "browser_kind"
            """),
        )
        parsed = parser.Parser().program_from_file("main", parse(browser_src))
        browser_c = c.emit(
            mir.lower(tir.elaborate(parsed, "Main", vocab.build_config("browser")))
        ).source
        self.assertIn("browser_kind", browser_c)
        self.assertNotIn("native_kind", browser_c)

        # Inactive cfg-gated imports can name modules absent from disk or with host-only errors.
        load_program(
            {
                "app/main.volute": """
                    import {
                      cfg(host = browser)
                      web.dom { Canvas }
                    }
                    struct Main
                      def main() = ()
                """
            }
        )
        load_program(
            {
                "src/web/dom.volute": """
                    export { Canvas }
                    struct Canvas { bad: DoesNotExist }
                """,
                "app/main.volute": """
                    import {
                      cfg(host = browser)
                      web.dom { Canvas }
                    }
                    struct Main
                      def main() = ()
                """,
            }
        )

        # Invalid cfg predicates are rejected on declarations and imports.
        invalid_cases = (
            "cfg(os = linux) struct S struct Main def main() = ()",
            "cfg(host = deno) struct S struct Main def main() = ()",
            "cfg(arch = arm64) struct S struct Main def main() = ()",
            "cfg(host = browser) cfg(arch = bad) impl Int32 = def f(self) = () struct Main def main() = ()",
            "import { cfg(host = bad) foo { Bar } } struct Main def main() = ()",
        )
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "invalid-cfg")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_comptime_values_and_value_parameters(self) -> None:
        # 1. Value-parameterized structs, enums, methods, traits, inference, derive(PartialEq),
        #    and reading value parameters (and array `.len()`) at runtime.
        value_param_decls = textwrap.dedent("""\
            struct Buf<T, n: USize> { data: [n]T }
              def size(self) noa -> USize = n
              def data_len(self) noa -> USize = self.data.len()
              def first(self) noa -> T = self.data[0]

            derive(PartialEq, Eq)
            struct Tagged<T, k: Int32> { value: T }
              def tag(self) noa -> Int32 = k

            enum MaybeArr<n: USize>
              | Full { data: [n]Int32 }
              | Empty

              def total(self) noa -> Int32 =
                match self with
                  | MaybeArr::Empty -> 0
                  | MaybeArr::Full { data } -> Math::sum(data)

            trait Scale<factor: Int32> =
              def scaled(self) noa -> Int32

            trait AddBias<bias: Int32, Out = Self> =
              def biased(self) noa -> Out

            for<k: Int32>
            impl Int32: Scale<k> =
              def scaled(self) noa -> Int32 = self * k

            for<b: Int32>
            impl Int32: AddBias<b> =
              def biased(self) noa -> Int32 = self + b

            struct Flag<on: Bool>
              def is_on() noa -> Bool = on
              def add_const<k: Int32>(self) noa -> Int32 = k
              def static_const<k: Int32>() noa -> Int32 = k

            struct Math
              def sum<n: USize>(xs: [n]Int32) noa -> Int32 =
                var total = 0;
                var i: USize = 0;
                while i < n do
                ( total = total + xs[i];
                  i = i + 1 );
                total

              def dot<n: USize>(a: Buf<Int32, n>, b: Buf<Int32, n>) noa -> Int32 =
                var total = 0;
                var i: USize = 0;
                while i < n do
                ( total = total + a.data[i] * b.data[i];
                  i = i + 1 );
                total
            """)
        with self.subTest("value_params_inference_traits_and_derive"):
            body = textwrap.dedent("""\
                var a = Buf { data = [1, 2, 3] };
                var b: Buf<Int32, 1 + 2> = Buf { data = [4, 5, 6] };
                var t1: Tagged<Int32, 9> = Tagged { value = 5 };
                var t2: Tagged<Int32, 4 + 5> = Tagged { value = 5 };
                var t3: Tagged<Int32, 9> = Tagged { value = 6 };
                var empty_buf: Buf<Int32, 0> = Buf { data = [] };
                var m1: MaybeArr<3> = MaybeArr::Full { data = [7, 8, 9] };
                var m2: MaybeArr<3> = MaybeArr::Empty;
                show(fmt(
                  "{} {} {} {} {} {} {} {} {} {} {} {}",
                  a.size(),
                  a.data_len(),
                  a.first(),
                  t1 == t2,
                  t1 == t3,
                  t1.tag(),
                  empty_buf.size(),
                  m1.total(),
                  m2.total(),
                  Math::sum([10, 20, 30, 40]),
                  Math::dot(a, b),
                  Scale<3 + 4>::scaled(6),
                ));
                show(fmt(
                  "{} {} {} {}",
                  Flag<true>::is_on(),
                  Flag<true>::static_const<17>(),
                  (Flag<true> {}).add_const::<25>(),
                  AddBias<10>::biased(32),
                ))
                """)
            self.assertEqual(
                run(main_program(body, value_param_decls)),
                "3 3 1 true false 9 0 24 0 100 32 42\ntrue 17 25 42\n",
            )

        # 2. Closed comptime scalar expressions: arithmetic, bitwise, conversions, loops,
        #    mutable locals, `if`/`match`, and deep recursion (`H::f(900)` without RecursionError).
        comptime_decls = textwrap.dedent("""\
            struct K
              def fib(n: USize) noa -> USize =
                if n <= 1 then n else K::fib(n - 1) + K::fib(n - 2)

              def sum_to(limit: USize) noa -> USize =
                var i: USize = 0;
                var acc: USize = 0;
                while i <= limit do
                ( acc = acc + i;
                  i = i + 1 );
                acc

              def bits() noa -> USize =
                var mask: USize = ((1 << 4) | 3) & (~1);
                (mask >> 1) + USize(Int32(4) / Int32(2))

              def deep(x: Int32) noa -> Int32 =
                if x == 0 then 1 else K::deep(x - 1)

              def deep_non_tail(x: Int32) noa -> Int32 =
                if x == 0 then 0 else 1 + K::deep_non_tail(x - 1)

            struct Tag<n: Int32>
              def value() noa -> Int32 = n
            """)
        with self.subTest("comptime_eval_loops_bitwise_and_deep_recursion"):
            body = textwrap.dedent("""\
                var fib_arr: [K::fib(6)]Int32 = [1, 2, 3, 4, 5, 6, 7, 8];
                var sum_arr: [K::sum_to(3)]Int32 = [1, 2, 3, 4, 5, 6];
                var bit_arr: [K::bits()]UInt8 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                show(fmt(
                  "{} {} {} {} {}",
                  fib_arr.len(),
                  sum_arr.len(),
                  bit_arr.len(),
                  Tag<K::deep(900)>::value(),
                  Tag<K::deep_non_tail(900)>::value(),
                ))
                """)
            self.assertEqual(
                run(main_program(body, comptime_decls)),
                "8 6 11 1 900\n",
            )

        # 3. Order independence: impls and structs can reference later impls/structs/helpers,
        #    sibling methods in the same impl, and trait impls on types with comptime arithmetic.
        order_decls = textwrap.dedent("""\
            struct Tag<n: Int32>
            struct First<n: Int32>

            impl First<Tag<1 + 1>::count()> =
              def ok() noa -> Int32 = 77

            impl Tag<1 + 1> =
              def count() noa -> Int32 = 7
              def make() noa -> First<Tag<1 + 1>::count()> = First {}

            struct Frame { tiles: [K::probe()]UInt8 }
            struct Helper
            impl Helper =
              def four() noa -> USize = 4
            struct K
            impl K =
              def probe() noa -> USize = Helper::four()

            struct Vec<n: USize> { data: [n]Int32 }
            impl Vec<1 + 1>: Add =
              def add(self, other: Self) -> Self =
                Vec { data = [self.data[0] + other.data[0], self.data[1] + other.data[1]] }
            """)
        with self.subTest("order_independent_resolution"):
            body = textwrap.dedent("""\
                var f: First<7> = Tag<2>::make();
                var frame = Frame { tiles = [1, 2, 3, 4] };
                var v = Vec { data = [10, 20] } + Vec { data = [3, 4] };
                show(fmt("{} {} {} {}", First<7>::ok(), frame.tiles.len(), v.data[0], v.data[1]))
                """)
            self.assertEqual(
                run(main_program(body, order_decls)),
                "77 4 13 24\n",
            )

        # 4. Checked integer overflow in comptime arithmetic and conversions.
        overflow_cases = (
            "struct Small<n: UInt8> struct Main def main() = var s: Small<255 + 1> = Small {}; ()",
            "struct Small<n: USize> struct Main def main() = var s: Small<0 - 1> = Small {}; ()",
            "struct Small<n: Int8> struct Main def main() = var s: Small<-(0 - 128)> = Small {}; ()",
            "struct Small<n: Int8> struct Main def main() = var s: Small<((0 - 128) / (0 - 1))> = Small {}; ()",
            "struct Small<n: UInt8> struct Main def main() = var s: Small<UInt8(256)> = Small {}; ()",
            "struct Small<n: UInt8> struct Main def main() = var s: Small<(1 << 8)> = Small {}; ()",
        )
        for bad in overflow_cases:
            with self.subTest(overflow=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "literal-out-of-range")

        # 5. Rejected non-comptime constructs (open param arithmetic, aggregates, floats,
        #    non-noa calls, Mem::size_of, division by zero, bad value param type).
        not_comptime_cases = (
            "struct S<n: USize> { a: [n + 1]Int32 } struct Main def main() = ()",
            "struct Box { x: USize } struct K def f() noa -> USize = var b = Box { x = 4 }; b.x struct Main def main() = var a: [K::f()]Int32 = [1, 2, 3, 4]; ()",
            "struct K def f() -> USize = 3 struct Main def main() = var a: [K::f()]Int32 = [1, 2, 3]; ()",
            "import { prelude.heap { Mem } } struct Main def main() = var a: [Mem::size_of<Int32>()]UInt8 = [0, 0, 0, 0]; ()",
            "struct Main def main() = var a: [4 / 0]Int32 = []; ()",
            "struct Bad<x: Float32> struct Main def main() = ()",
            "struct K def f() noa -> USize = var x: Float64 = 1.0 + 2.0; 2 struct Main def main() = var a: [K::f()]Int32 = [1, 2]; ()",
        )
        for bad in not_comptime_cases:
            with self.subTest(not_comptime=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "not-comptime")

        # 6. Comptime cycles are detected cleanly.
        cycle_cases = (
            "struct K def f(x: USize) noa -> USize = K::f(x) struct Main def main() = var a: [K::f(1)]Int32 = []; ()",
            "struct A<n: Int32> struct B<n: Int32> impl A<B<1>::g()> = def f() noa -> Int32 = 1 impl B<A<1>::f()> = def g() noa -> Int32 = 1 struct Main def main() = ()",
            "struct A { xs: [A::n()]Int32 } impl A = def n() noa -> USize = var a = A { xs = [] }; 0 struct Main def main() = ()",
        )
        for bad in cycle_cases:
            with self.subTest(cycle=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "comptime-cycle")

        # 7. Type vs value argument mismatches and unconstrained value parameters.
        kind_cases = (
            (
                "type-mismatch",
                "struct Buf<T, n: USize> { data: [n]T } struct Main def main() = var b: Buf<Int32, Int32> = Buf { data = [] }; ()",
            ),
            (
                "type-mismatch",
                "struct Buf<T, n: USize> { data: [n]T } struct Main def main() = var b: Buf<3, 4> = Buf { data = [] }; ()",
            ),
            (
                "type-mismatch",
                "struct S<n: Int32> { a: [n]Int32 } struct Main def main() = ()",
            ),
            (
                "unconstrained-type-parameter",
                "struct S for<n: USize> impl S = def f(self) = () struct Main def main() = ()",
            ),
            (
                "default-type-parameter",
                "trait Bad<T = Int32, n: USize> struct Main def main() = ()",
            ),
        )
        for err_id, bad in kind_cases:
            with self.subTest(kind=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, err_id)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_index_and_index_mut_traits(self) -> None:
        declarations = textwrap.dedent("""\
            struct PairMap { k0: Text, v0: Int32, has0: Bool }
              def empty() -> PairMap = PairMap { k0 = "", v0 = 0, has0 = false }

            impl PairMap: Index<Text, Option<Int32>> =
              def index(self, key: Text) -> Option<Int32> =
                if self.has0 and self.k0 == key then Option::Some { value = self.v0 } else Option::None

            impl PairMap: IndexMut<Text, Int32> =
              def index_mut(*self, key: Text, value: Int32) =
                self.k0 = key;
                self.v0 = value;
                self.has0 = true

            struct Util
              def put_and_read<C: Index<Text, Option<Int32>> + IndexMut<Text, Int32>>(
                m: *C,
                key: Text,
                value: Int32,
              ) -> Int32 =
                m[key] = value;
                match m[key] with
                  | Option::Some { value } -> value
                  | Option::None -> -1
            """)
        body = textwrap.dedent("""\
            var m = PairMap::empty();
            var before = match m["x"] with
              | Option::Some { value } -> value
              | Option::None -> -1;
            m["x"] = 42;
            var p = &m;
            var after = match p["x"] with
              | Option::Some { value } -> value
              | Option::None -> -1;
            p["y"] = 99;
            var via_ptr = match m["y"] with
              | Option::Some { value } -> value
              | Option::None -> -1;
            var via_generic = Util::put_and_read(p.raw(), "z", 7);
            show(fmt("{} {} {} {}", before, after, via_ptr, via_generic))
            """)
        self.assertEqual(run(main_program(body, declarations)), "-1 42 99 7\n")

        for bad, err_id in (
            ('var x = "a"[0]; ()', "unsatisfied-bound"),
            ('PairMap::empty()["x"] = 1', "not-assignable"),
        ):
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                compile_text(main_program(bad, declarations))
            self.assertEqual(raised.exception.id, err_id)


#
# Test helpers
#


def execute(program: mir.Program) -> str:
    assert CC is not None
    main_fn = next(f for f in program.functions if f.export == "main")
    match main_fn.result_scalar:
        case "i32":
            body = 'int32_t out = (int32_t)volute_main();\n    printf("%" PRId32 "\\n", out);'
        case "i64":
            body = 'int64_t out = (int64_t)volute_main();\n    printf("%" PRId64 "\\n", out);'
        case "f32" | "f64":
            body = 'double out = (double)volute_main();\n    printf("%.17g\\n", out);'
        case None:
            body = "volute_main();"
        case _:
            raise AssertionError(f"unexpected result scalar {main_fn.result_scalar}")
    with tempfile.TemporaryDirectory() as directory:
        bundle = dist.build(
            program, Path(directory) / "input", "native", emit_only=True
        )
        driver = Path(directory) / "driver.c"
        driver.write_text(
            textwrap.dedent(f"""\
                #include <inttypes.h>
                #include <stdio.h>
                #include "input.h"
                int main(void) {{
                    {body}
                    if (volute_report_leaks() != 0) return 2;
                    return 0;
                }}
                """),
            encoding="utf-8",
        )
        exe = Path(directory) / "input_exe"
        rt = dist.runtime_dir()
        subprocess.run(
            (
                CC,
                "-std=c11",
                f"-I{directory}",
                f"-I{rt}",
                str(bundle.c_source),
                str(rt / "volute_runtime_core.c"),
                str(rt / "volute_runtime_native.c"),
                str(driver),
                "-lm",
                "-o",
                str(exe),
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        result = subprocess.run((str(exe),), check=True, capture_output=True, text=True)
        return result.stdout.strip()


def spell_float(value: float, bits: int) -> str:
    """A float as JavaScript spells a number, worked out from the definition
    with exact fractions: of the decimals that round to the float, at `bits`
    of mantissa, one with the fewest digits; of those the nearest; of two as
    near, the even one."""
    if value != value:
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "0"
    exact = abs(Fraction(value))
    least = -1074 if bits == 53 else -149

    def nearest(number: Fraction) -> Fraction:
        """The float nearest a number, a tie going to the even mantissa."""
        log2 = number.numerator.bit_length() - number.denominator.bit_length()
        log2 -= Fraction(2) ** log2 > number
        unit = Fraction(2) ** max(log2 - bits + 1, least)
        whole, rest = divmod(number, unit)
        return (whole + (rest * 2 > unit or (rest * 2 == unit and whole % 2))) * unit

    log10 = len(str(exact.numerator)) - len(str(exact.denominator))
    log10 -= Fraction(10) ** log10 > exact
    for count in range(1, 18):
        unit = Fraction(10) ** (log10 - count + 1)
        below = exact // unit
        fitting = [d for d in (below, below + 1) if nearest(d * unit) == exact]
        if fitting:
            best = min(fitting, key=lambda d: (abs(d * unit - exact), d % 2))
            break
    else:
        raise AssertionError(f"{value} has no decimal of 17 digits")
    text = str(best).rstrip("0")
    point = log10 + 1 + (len(str(best)) - count)
    count = len(text)
    if count <= point <= 21:
        body = text + "0" * (point - count)
    elif 0 < point <= 21:
        body = f"{text[:point]}.{text[point:]}"
    elif -6 < point <= 0:
        body = "0." + "0" * -point + text
    else:
        rest = f".{text[1:]}" if count > 1 else ""
        body = f"{text[0]}{rest}e{'-' if point < 1 else '+'}{abs(point - 1)}"
    return ("-" if value < 0 else "") + body


def run_program(program: mir.Program) -> tuple[str, str]:
    """Compile a lowered program to a native binary, run it, and answer `(stdout, stderr)`."""
    with tempfile.TemporaryDirectory() as directory:
        bundle = dist.build(program, Path(directory) / "main", "native")
        result = subprocess.run(
            (str(bundle.entry),), capture_output=True, text=True, check=True
        )
        return result.stdout, result.stderr


def run_both(
    text: str, arch: vocab.Arch = vocab.DEFAULT_CONFIG.arch
) -> tuple[str, str]:
    """Compile a program to a native binary, run it, and answer `(stdout, stderr)`."""
    return run_program(compile_text(text, arch))


def run(text: str, arch: vocab.Arch = vocab.DEFAULT_CONFIG.arch) -> str:
    """Compile a program to a native binary, run it, and assert zero leaks."""
    stdout, stderr = run_both(text, arch)
    assert stderr == "", f"unexpected stderr (memory leak?):\n{stderr}"
    return stdout


def main_program(body: str, declarations: str = "") -> str:
    """A program whose `main` is the body; `show(x)` prints x and a newline."""
    return "\n".join(
        (
            declarations,
            'struct Print extern def print(text: Text) from "volute_runtime__print_utf8"',
            "struct Main",
            '  def show<T: Display>(value: T) = Print::print(fmt("{}\\n", value))',
            "  def main() =",
            textwrap.indent(body.replace("show(", "Main::show("), "    "),
        )
    )


def compile_text(
    text: str, arch: vocab.Arch = vocab.DEFAULT_CONFIG.arch
) -> mir.Program:
    parsed = parser.Parser().program_from_file("main", parse(text))
    return mir.lower(tir.elaborate(parsed, "Main", vocab.build_config("native", arch)))


def load_program(files: dict[str, str], entry: str = "app/main.volute") -> mir.Program:
    """Write the files to a workspace (`src/` + entry), then lower to MIR."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(textwrap.dedent(text))
        parsed = parser.Parser().parse_program(root / entry, root / "src")
        return mir.lower(tir.elaborate(parsed, "Main"))


def parse(text: str) -> ast.File:
    return parser.Parser().parse(source.File(Path("backend.volute"), text))


if __name__ == "__main__":
    unittest.main()
