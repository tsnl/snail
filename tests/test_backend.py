import io
import itertools
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Mapping
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import fuzz

from snail import (
    ast,
    dist,
    feedback,
    hir,
    lir,
    mir,
)
from snail.compiler import Arch, Config, Stages, build, compile_program
from snail.feedback import UserError
from snail.parser import Parser

__all__ = ["BackendTests"]


WASM_OPT = shutil.which("wasm-opt")
NODE = shutil.which("node")
HAS_TOOLS = WASM_OPT is not None and NODE is not None
ARCHES: tuple[Arch, ...] = ("wasm32", "wasm64")

#
# Compiler and integration tests
#


class BackendTests(unittest.TestCase):
    def test_browser_runner(self) -> None:
        serve = Mock(side_effect=KeyboardInterrupt)
        instance = SimpleNamespace(server_port=12345, serve_forever=serve)
        with (
            patch.object(
                dist, "ThreadingHTTPServer", return_value=nullcontext(instance)
            ) as server,
            patch.object(dist.webbrowser, "open") as open_browser,
            patch("builtins.print"),
        ):
            self.assertEqual(dist.execute(Path("build/main"), "browser"), 0)
            server.assert_called_once()
            open_browser.assert_called_once_with("http://127.0.0.1:12345/main.html")
            serve.assert_called_once()

    def test_static_calls_and_extern_signatures(self) -> None:
        stages = compile_text(
            textwrap.dedent("""\
                def Print := struct {};
                impl Print {
                    extern def print_utf8(text: Span(u8)) from "print";
                }
                def main(): unit = Print.print_utf8("hello".utf8());
                """)
        )
        _, print_impl = stages.parsed[0].definitions
        (main,) = stages.parsed[0].functions
        assert isinstance(print_impl, ast.Impl)
        self.assertEqual(print_impl.members[0].link_name, "print")
        self.assertIsNone(print_impl.members[0].body)
        # A type's method is called on the type's name.
        call = main.body
        assert isinstance(call, ast.MethodCallExpr)
        assert isinstance(call.receiver, ast.NameExpr)
        self.assertEqual(call.receiver.name, "Print")
        extern = next(f for f in stages.executable.functions if f.link_name is not None)
        self.assertEqual(extern.name, "main.Print.print_utf8")
        self.assertEqual(extern.result, lir.Empty())
        # A struct holds fields alone, and a trait declares no imports.
        for text in (
            'def A := struct { extern def f() from "f" };',
            'def T := trait { extern def f() from "f"; };',
            'def A := struct {}; impl A { extern def f(x) from "f"; }',
            'def A := struct {}; impl A { extern f(x: i32) from "f"; }',
            "extern Print = print(text: string)",
        ):
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(text)
            self.assertEqual(raised.exception.id, "invalid-syntax")
        # A type's member that is read, not called, is an enum's case.
        with self.assertRaises(UserError) as raised:
            compile_text("def A := struct {};\ndef main(): unit = A.field;")
        self.assertEqual(raised.exception.id, "not-an-enum")
        # The host supplies one function for an import, not one per type: an
        # extern def takes no type parameters, and neither does its impl.
        with self.assertRaises(UserError) as raised:
            compile_text(
                textwrap.dedent("""\
                    def A := struct {};
                    impl A {
                        for[T: Type]
                        extern def f(x: T) from "f";
                    }
                    """)
            )
        self.assertEqual(raised.exception.id, "invalid-syntax")
        with self.assertRaises(UserError) as raised:
            compile_text(
                textwrap.dedent("""\
                    def A(T: Type) := struct { x: T };
                    for[T: Type]
                    impl A(T) {
                        extern def f() from "f";
                    }
                    def main(): unit = ();
                    """)
            )
        self.assertEqual(raised.exception.id, "extern-signature")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_an_extern_def_is_a_method(self) -> None:
        # It may take `self`, sit beside defined methods, and satisfy a trait.
        declarations = textwrap.dedent("""\
            def Sink := trait {
                def write(self, text: string): unit;
                def line(self, text: string): unit = self.write(fmt("{}\\n", text));
            };
            def Console := struct { tag: i32 };
            impl Console: Sink {
                extern def write(self, text: string) from "snail_runtime__write_to";
            }
            def Null := struct {};
            impl Null: Sink {
                extern def write(self, text: string) from "snail_runtime__print_utf8";
            }
            def G := struct {};
            impl G {
                for[S: Sink]
                def twice(sink: S, text: string): unit = { sink.line(text); sink.line(text) };
            }
            """)
        text = main_program('G.twice(Null {}, "to a trait")', declarations)
        self.assertEqual(run(text), "to a trait\nto a trait\n")
        # The host is handed `self` first, then the text, each by its address.
        wat = compile_text(
            main_program('Console { tag = 1 }.line("x")', declarations)
        ).wat
        self.assertIn(
            '(import "snail_runtime" "snail_runtime__write_to" (func $"main.Console as main.Sink.write" (param $"self" i32) (param $"text" i32)))',
            wat,
        )
        failures = {
            # An extern def is held to the trait's signature like any method.
            'def Tr := trait {\n    def f(self): i32;\n};\ndef S := struct {};\nimpl S: Tr {\n    extern def f(self): string from "f";\n}': "signature-mismatch",
            'def Tr := trait {\n    def f(self): i32 = 1;\n};\ndef S := struct {};\nimpl S: Tr {\n    extern def f(self): i32 from "f";\n}': "override",
        }
        for extra, id_ in failures.items():
            with self.subTest(extra=extra):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program('print("x")', extra))
                self.assertEqual(raised.exception.id, id_)

    def test_only_reachable_specializations_are_lowered(self) -> None:
        stages = compile_text(
            textwrap.dedent("""\
            def main(): i32 = id(1) + id(2);
            def unused(): string = id("never lowered");
            for[T: Type]
            def id(value: T): T = value;
            """)
        )
        self.assertEqual(
            [f.name for f in stages.executable.functions],
            ["main.main", "main.id<i32>"],
        )
        text = lir.format_lir(stages.executable)
        self.assertIn("(call main.id<i32> 1)", text)
        self.assertIn('(func $"main.id<i32>"', stages.wat)

    def test_rule_diagnostics(self) -> None:
        cases = (
            (
                "def Main := struct {}; impl Main { def main(): unit = (); }",
                "invalid-entry",
            ),
            (
                "def main(x: i32): unit = ();",
                "invalid-entry",
            ),
            (
                "for[T: Type] def main(): unit = ();",
                "invalid-entry",
            ),
            (
                'extern def main(): unit from "m";',
                "invalid-entry",
            ),
            (
                "def main(): unit = { let x = 1.5 & 2.5; () };",
                "undefined-operator",
            ),
            (
                "def main(): unit = { let x = -true; () };",
                "undefined-operator",
            ),
            (
                'def main(): unit = { let x = "a" + "b"; () };',
                "undefined-operator",
            ),
            (
                "def main(): unit = { let x = i32(true); () };",
                "invalid-conversion",
            ),
            (
                "def main(): unit = { let x: u8 = 256; () };",
                "literal-out-of-range",
            ),
            (
                "def main(): unit = { let x = [1].span(); let y = x[i32(0)]; () };",
                "type-mismatch",
            ),
            (
                "def main(): unit = { let x = []; () };",
                "missing-annotation",
            ),
            (
                "def main(): unit = { let x = if (true) { 1 } else { false }; () };",
                "type-mismatch",
            ),
            (
                "def I := trait { def f(self): i32; def g(self): i32 = 1; }; def S := struct {}; impl S: I { def f(self): i32 = 2; def g(self): i32 = 3; }",
                "override",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; impl S: I {}",
                "missing-implementation",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; impl S: I { def h(self): unit = (); }",
                "not-a-trait-method",
            ),
            ("def S := struct {}; impl S: i32 {}", "not-a-trait"),
            (
                "def main(): unit = { let a: Span(i32) = [1, 2]; () };",
                "type-mismatch",
            ),
            (
                "def Box(T) := struct { value: T };",
                "invalid-syntax",
            ),
            # Bounds hold wherever a type is written, used or not.
            (
                "def Shape := trait { def area(self): i32; }; def Inner(U: Shape) := struct { u: U }; def Box(T: Type) := struct { inner: Inner(T) };",
                "unsatisfied-bound",
            ),
            (
                "def Shape := trait { def area(self): i32; }; def Inner(U: Shape) := struct { u: U }; def E(T: Type) := enum { A { value: Inner(T) } };",
                "unsatisfied-bound",
            ),
            (
                "def Shape := trait { def area(self): i32; }; def Inner(U: Shape) := struct { u: U }; def S := struct {}; impl S { def f(x: Inner(i32)): unit = (); }",
                "unsatisfied-bound",
            ),
            (
                "def Shape := trait { def area(self): i32; }; def Inner(U: Shape) := struct { u: U }; for[T: Type] impl Inner(T) { def f(self): unit = (); }",
                "unsatisfied-bound",
            ),
            (
                "def Shape := trait { def area(self): i32; }; def Inner(U: Shape) := struct { u: U }; def K := trait { def f(self): Inner(bool); };",
                "unsatisfied-bound",
            ),
            # A field's bounds hold by the impls that settle: F holds a
            # closure, so it has no automatic Eq.
            (
                "def NeedsEq(T: Eq) := struct { x: T }; def F := struct { f: Fn(i32) -> i32 }; def G := struct { n: NeedsEq(F) };",
                "unsatisfied-bound",
            ),
            (
                "def S := struct { f: Fn(i32) -> i32 }; def same(a: S, b: S): bool = a == b;",
                "undefined-operator",
            ),
            # `a == b` is `a.eq(b)`, so its `eq` takes a receiver.
            (
                "def S := struct { x: i32 }; impl S { def eq(other: S): bool = true; } def same(a: S, b: S): bool = a == b;",
                "receiver-mismatch",
            ),
            # `a == b` is a bool, whatever `eq` it calls.
            (
                "def P := struct { x: i32 }; impl P { def eq(self, other: Self): i32 = 7; } def f(a: P, b: P): i32 = a == b;",
                "type-mismatch",
            ),
            (
                "def main(): unit = { let r = {a = 1} == {a = 1}; () };",
                "undefined-operator",
            ),
            (
                "for[T: Type] def same(a: T, b: T): bool = a == b; def main(): unit = { let b = same(1, 1); () };",
                "undefined-operator",
            ),
            ("def S := struct {}; impl S: Eq {}", "unsatisfied-bound"),
            ("def E := trait: Missing {};", "missing-symbol"),
            (
                "def P := trait { def p(self): i32; }; def E := trait: P {}; def S := struct {}; impl S: E {} for[T: E] def g(x: T): unit = (); def main(): unit = g(S {});",
                "unsatisfied-bound",
            ),
            (
                "def A := trait { def a(self): i32; }; def B := trait { def b(self): i32; }; for[T: B] impl T: A { def a(self): i32 = self.b(); } for[T: A] impl T: B { def b(self): i32 = self.a(); } def main(): unit = { let x = 1.a(); () };",
                "bound-cycle",
            ),
            (
                "def main(): unit = { let a: Arr(i32, 2) = [1, 2, 3]; () };",
                "type-mismatch",
            ),
            (
                "def main(): unit = { let a = [1].span(); let b: Arr(i32, 1) = a; () };",
                "type-mismatch",
            ),
            (
                "def S := struct {}; for[T: Type] impl S {}",
                "unconstrained-type-parameter",
            ),
            ("def S(T: i32) := struct { x: T };", "type-mismatch"),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; impl S: I { def f(self): unit = (); } def main(): unit = { let x = S {}.f(); () };",
                "signature-mismatch",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; impl S: I { def f(self): i32 = 1; } for[T: Type] impl T: I { def f(self): i32 = 2; } def main(): unit = { let x = S {}.f(); () };",
                "overlapping-impls",
            ),
            (
                # Blanket impls that share only some types meet at a call.
                "def A := trait {}; def B := trait {}; def I := trait { def f(self): i32; }; def S := struct {}; impl S: A {} impl S: B {} for[T: A] impl T: I { def f(self): i32 = 1; } for[T: B] impl T: I { def f(self): i32 = 2; } def main(): unit = { let x = S {}.f(); () };",
                "ambiguous-method",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; for[T: I] def g(x: T): unit = (); def main(): unit = g(S {});",
                "unsatisfied-bound",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; def B(T: I) := struct { x: T }; def main(): unit = { let b = B { x = S {} }; () };",
                "unsatisfied-bound",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; def main(): unit = { let i: I = S {}; () };",
                "trait-as-type",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def f(c: C): i32 = match (c) { C.A => 1 }; def main(): unit = { let x = f(C.A); () };",
                "non-exhaustive-match",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def f(c: C): i32 = match (c) { C.A => 1, C.B { value = 0 } => 2 }; def main(): unit = { let x = f(C.A); () };",
                "non-exhaustive-match",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def main(): unit = { let x = C.D; () };",
                "missing-case",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def main(): unit = { let x = C.B; () };",
                "field-mismatch",
            ),
            (
                "def C := enum { A, B { f: Fn(i32) -> i32 } }; def main(): unit = { let x = C.A == C.A; () };",
                "undefined-operator",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def main(): unit = match (1) { C.A => (), _ => () };",
                "pattern-mismatch",
            ),
            (
                "def L(T: Type) := enum { E, N { value: T } }; def main(): unit = { let x = L.E; () };",
                "cannot-infer",
            ),
            # A local's name hides every other: a type's, a struct's, an enum's.
            (
                "def S := struct { x: i32 }; def main(): unit = { let S = 1; let s = S { x = 1 }; () };",
                "not-a-struct",
            ),
            (
                "def E := enum { A, B }; def main(): unit = { let E = 1; let e = E.A; () };",
                "missing-field",
            ),
            # An argument of another shape than its parameter is no type
            # the parameter's type parameters could stand for.
            (
                "def Pair(A: Type, B: Type) := struct { a: A, b: B }; def Other(A: Type, B: Type) := struct { a: A, b: B }; for[T: Type] def f(p: Pair(T, T)): T = p.a; def main(): unit = { let q = f(Other { a = 1, b = 2 }); () };",
                "type-mismatch",
            ),
            (
                "for[T: Type] def f(p: &T): unit = (); def main(): unit = f(1);",
                "type-mismatch",
            ),
            # Any other difference is found once the type arguments are
            # inferred and their bounds hold.
            (
                "for[T: Type] def f(x: i32): Arr(T, 0) = []; def main(): unit = { let a = f(true); () };",
                "cannot-infer",
            ),
            (
                "def I := trait { def f(self): i32; }; for[T: I] def g(x: T, y: i32): unit = (); def main(): unit = g(1, true);",
                "unsatisfied-bound",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct {}; def B(T: I) := struct { x: T, y: i32 }; def main(): unit = { let b = B { x = S {}, y = true }; () };",
                "unsatisfied-bound",
            ),
            # The type expected teaches the type arguments it can, though
            # another part of it differs.
            (
                "def Pair(A: Type, B: Type) := struct { a: A, b: B }; for[T: Type] def mk(): Pair(T, i32) = mk(); def main(): unit = { let p: Pair(i64, i64) = mk(); () };",
                "type-mismatch",
            ),
            (
                "def main(): unit = { let f = |x| x; () };",
                "missing-annotation",
            ),
            (
                "def C := enum { A, B { value: i32 } }; def main(): unit = { let C.A = C.A; () };",
                "refutable-pattern",
            ),
            (
                "def main(): unit = { let { a = 1 } = { a = 2 }; () };",
                "refutable-pattern",
            ),
            (
                "def main(): unit = { let { a } = 1; () };",
                "pattern-mismatch",
            ),
            (
                "def main(): unit = { let { z } = { a = 1 }; () };",
                "missing-field",
            ),
            (
                "def main(): unit = { let x = 1; let y = x(2); () };",
                "not-a-closure",
            ),
            (
                "def main(): unit = { let f = |x: i32| x; let y = f(); () };",
                "argument-count",
            ),
            (
                "def main(): unit = { let f: Fn(i32) -> bool = |x| x; () };",
                "type-mismatch",
            ),
            # A method reads a field through `self`: its name alone is unknown.
            (
                "def S := struct { x: i32 }; impl S { def f(self): i32 = x; }",
                "missing-symbol",
            ),
            # A type parameter is opaque: it has its bounds' methods alone.
            (
                "def I := trait { def f(self): i32; }; def S := struct { x: i32 }; impl S: I { def f(self): i32 = self.x; } for[T: I] def g(v: T): i32 = v.x; def main(): unit = { let y = g(S { x = 1 }); () };",
                "missing-field",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct { x: i32 }; impl S: I { def f(self): i32 = self.x; } for[T: I] def g(v: T): i32 = v; def main(): unit = { let y = g(S { x = 1 }); () };",
                "type-mismatch",
            ),
            (
                "def I := trait { def f(self): i32; }; def S := struct { x: i32 }; impl S: I { def f(self): i32 = self.x; } for[T: Type] def g(v: T): i32 = v.f(); def main(): unit = { let y = g(S { x = 1 }); () };",
                "missing-method",
            ),
            (
                "def Box(T: Type) := struct { value: T }; for[T: Type] impl Box(T) { for[U: Type] def make(): i32 = 1; } def main(): unit = { let b = Box(i32).make(); () };",
                "cannot-infer",
            ),
            (
                "def Box(T: Type) := struct { value: T }; for[T: Type] def grow(x: T): unit = grow(Box { value = x }); def main(): unit = grow(1);",
                "specialization-limit",
            ),
            (
                "def Pair(T: Type) := struct { a: T, b: T }; "
                "def Nest(T: Type) := enum { Leaf { v: T }, More { x: &Nest(Pair(T)) } }; "
                "def main(): unit = { let n: Nest(i32) = Nest.Leaf { v = 1 }; () };",
                "specialization-limit",
            ),
        )
        for text, id_ in cases:
            with self.subTest(text=text):
                with self.assertRaises(UserError) as raised:
                    compile_text(text)
                self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_numeric_control_flow_and_recursion(self) -> None:
        cases = (
            (
                "def main(): i32 = 2 + 3 * 4;",
                "14",
            ),
            (
                "def main(): i32 = { let x = 1; { let x = 2; x } + x };",
                "3",
            ),
            (
                "def main(): i32 = { let x = 1; (if (false) { let x = 2; x } else { x }) + x };",
                "2",
            ),
            (
                "def main(): i32 = if (!(1.5 > 2.0)) { 1 } else { 0 };",
                "1",
            ),
            (
                "def main(): i32 = if (false) { 7 } else if (true) { 9 } else { 11 };",
                "9",
            ),
            (
                "def main(): i32 = if (false and (1 / 0 == 0)) { 7 } else { 9 };",
                "9",
            ),
            (
                "def main(): i32 = if (true or (1 / 0 == 0)) { 7 } else { 9 };",
                "7",
            ),
            (
                "def fib(n: i32): i32 = if (n <= 1) { n } else { fib(n - 1) + fib(n - 2) }; def main(): i32 = fib(10);",
                "55",
            ),
            (
                "def main(): i32 = { let x = if (true) { 4 } else { 5 }; x * 2 };",
                "8",
            ),
            (
                "def main(): i32 = i32(u8(300));",
                "44",
            ),
            (
                "def main(): i32 = { let x: usize = 3; i32(x * 2 - 1) };",
                "5",
            ),
            (
                "def main(): i32 = { let b: u8 = 200; i32(b + 100) };",
                "44",
            ),
            (
                "def main(): i32 = if (2 == usize(2)) { 1 } else { 0 };",
                "1",
            ),
            (
                "def main(): i32 = i32(i8(200));",
                "-56",
            ),
            (
                "def main(): i32 = i32(f64(7) / 2.0);",
                "3",
            ),
            (
                "def main(): i32 = i32(i64(1) << i64(40) >> i64(38));",
                "4",
            ),
            # Tail calls keep a deep loop from exhausting the stack.
            (
                "def loop(n: i32, acc: i32): i32 = if (n == 0) { acc } else { loop(n - 1, acc + 1) }; def main(): i32 = loop(1000000, 0);",
                "1000000",
            ),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(execute(compile_text(text)), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_zero_size_types_are_erased(self) -> None:
        program = textwrap.dedent("""\
            def Marker := struct {};
            def Wrapped := struct { marker: Marker, nothing: unit };
            def Mixed := struct { a: unit, b: i32, c: Marker, d: i32 };
            def Maybe(T: Type) := enum { None, Some { value: T } };
            impl Mixed {
                def sum(self): i32 = self.b + self.d;
            }
            for[T: Type]
            def id(x: T): T = x;
            def count(xs: Span(unit)): i32 = i32(xs.len());
            def payload(m: Maybe(unit)): i32 =
                match (m) {
                    Maybe.Some { value = () } => 7,
                    Maybe.None => 0,
                };
            def main(): i32 = {
                let u = ();
                let w = Wrapped { marker = Marker {}, nothing = id(u) };
                let m = Mixed { d = 4, c = w.marker, b = 3, a = w.nothing };
                let units: Arr(unit, 3) = [(), (), ()];
                let none: Arr(i32, 0) = [];
                m.sum() * 1000 + count(units.span()) * 100 + payload(Maybe.Some { value = () }) * 10 + i32(none.len())
            };
            """)
        stages = compile_text(program)
        self.assertEqual(execute(stages), "7370")
        # In a Mixed, `d` sits right after `b`: `a` and `c` take no room.
        wat = stages.wat
        total = next(
            f for f in wat.split("(func ") if f.startswith('$"main.Mixed.sum"')
        )
        self.assertIn("(i32.load offset=4 ", total)
        self.assertNotIn("offset=8", total)
        self.assertNotIn("Marker", wat)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_closures(self) -> None:
        program = textwrap.dedent("""\
            def Point := struct { x: i32, y: i32 };
            impl Point {
                def scaler(self): Fn(i32) -> i32 = |k| k * self.x + self.y;
            }
            def apply(f: Fn(i32) -> i32, x: i32): i32 = f(x);
            for[T: Type]
            def twice(f: Fn(T) -> T, x: T): T = f(f(x));
            def compose(f: Fn(i32) -> i32, g: Fn(i32) -> i32): Fn(i32) -> i32 = |x| g(f(x));
            def count(n: i32, step: Fn(i32) -> i32): i32 = if (n == 0) { 0 } else { step(count(n - 1, step)) };
            def main(): i32 = {
                let k = 3;
                let add = |x: i32| x + k;
                let unit_ = || ();
                let u = unit_();
                let both = compose(add, |x| x * 10);
                apply(|y| y * 2, 5) * 100000 + add(1) * 10000 + both(1) * 100
                    + twice(add, 1) + Point { x = 2, y = 1 }.scaler()(4) * 1000000
            };
            """)
        self.assertEqual(execute(compile_text(program)), "10044007")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_equality_and_derive(self) -> None:
        program = textwrap.dedent("""\
            def Point := struct
            { x: i32
            , y: i32 };

            def Shape := enum {
                Circle { center: Point, radius: f64 },
                Square { corner: Point, side: i32 },
                Empty,
            };

            def List(T: Type) := enum { Nil, Cons { head: T, tail: &List(T) } };

            def Pair(A: Type, B: Type) := struct
            { left: A
            , right: B };

            for[T: PartialEq]
            def same(a: T, b: T): bool = a == b;
            def bit(b: bool, place: i32): i32 = if (b) { place } else { 0 };
            def main(): i32 = {
                let p = Point { x = 1, y = 2 };
                let l = List.Cons { head = 1, tail = &List.Cons { head = 2, tail = &List(i32).Nil } };
                bit(p == Point { y = 2, x = 1 }, 1)
                    + bit(p != Point { x = 1, y = 3 }, 2)
                    + bit(Shape.Circle { center = p, radius = 1.5 } == Shape.Circle { radius = 1.5, center = p }, 4)
                    + bit(Shape.Circle { center = p, radius = 1.5 } == Shape.Square { corner = p, side = 1 }, 8)
                    + bit(l == List.Cons { head = 1, tail = &List.Cons { head = 2, tail = &List.Nil } }, 16)
                    + bit(l == List.Cons { head = 1, tail = &List.Nil }, 32)
                    + bit("héllo" == "héllo", 64)
                    + bit("a" != "b", 128)
                    + bit([1, 2, 3].span() == [1, 2, 3].span(), 256)
                    + bit(same(Pair { left = p, right = "x" }, Pair { left = p, right = "x" }), 512)
                    + bit(() == (), 1024)
                    + bit(Shape.Empty == Shape.Empty, 2048)
            };
            """)
        # Each comparison that holds sets its bit; the 8 and 32 ones must not.
        self.assertEqual(execute(compile_text(program)), "4055")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_arrays_compare(self) -> None:
        declarations = textwrap.dedent("""\
            def P := struct { x: i32, name: string };

            def Grid := struct { cells: Arr(i32, 4), at: P };

            def Never := struct {};

            impl Never: PartialEq {
                def eq(self, other: Never): bool = false;
            }

            def Hold := struct { f: Fn(i32) -> i32 };

            def Ask := struct {};

            impl Ask {
                for[T: PartialEq]
                def same(a: T, b: T): bool = a == b;
                for[T: Eq]
                def differ(a: T, b: T): bool = a != b;
                def both(a: Arr(P, 2), b: Arr(P, 2)): bool = a == b;
                def points(a: Arr(Pt, 3), b: Arr(Pt, 3)): bool = a == b;
                def three(n: i32): Arr(Pt, 3) =
                    [Pt { x = n, y = 1 }, Pt { x = 2, y = 2 }, Pt { x = 3, y = n }];
            }

            def Pt := struct { x: i32, y: i32 };
            """)
        setup = textwrap.dedent("""\
            let a = [1, 2, 3];
            let b = [1, 2, 4];
            let ps = [P { x = 1, name = fmt("a{}", 1) }, P { x = 2, name = "b" }];
            let qs = [P { x = 1, name = "a1" }, P { x = 2, name = "b" }];
            let rs = [P { x = 1, name = "a1" }, P { x = 2, name = "c" }];
            let grid = Grid { cells = [1, 2, 3, 4], at = P { x = 0, name = "o" } };
            let other = Grid { cells = [1, 2, 3, 5], at = P { x = 0, name = "o" } };
            """)
        cases = {
            # Element by element, in order, by each element's own `==`.
            "a == a": True,
            "a == b": False,
            "a != b": True,
            "a != a": False,
            "a.eq([1, 2, 3])": True,
            "a.ne(b)": True,
            "PartialEq.eq(a, b)": False,
            "ps == qs": True,
            "ps == rs": False,
            '["a", "b"] != ["a", "c"]': True,
            "[[1, 2], [3, 4]] == [[1, 2], [3, 4]]": True,
            "[[1, 2], [3, 4]] == [[1, 2], [3, 5]]": False,
            "[[1, 2].span()] == [[1, 2].span()]": True,
            # NaN equals nothing, itself included.
            "[0.0 / 0.0] == [0.0 / 0.0]": False,
            # Arrays of nothing still ask their elements.
            "[(), ()] == [(), ()]": True,
            "[Ask {}] == [Ask {}]": True,
            "[Never {}] == [Never {}]": False,
            "{ let none: Arr(i32, 0) = []; none == none }": True,
            # An array meets a bound its elements meet, and is compared where
            # a struct, a box or a span holds it.
            "Ask.same(a, a)": True,
            "Ask.same(ps, rs)": False,
            "Ask.differ(a, b)": True,
            "Ask.both(ps, qs)": True,
            "Ask.both(ps, rs)": False,
            # Arrays compared as the last thing a method does, their elements
            # values in memory with nothing to count.
            "Ask.points(Ask.three(1), Ask.three(1))": True,
            "Ask.points(Ask.three(1), Ask.three(2))": False,
            "grid == grid": True,
            "grid == other": False,
            "&[[1, 2], [3, 4]] == &[[1, 2], [3, 4]]": True,
            "[a, b].span() == [a, b].span()": True,
            "[a, b].span() == [a, a].span()": False,
        }
        steps = "".join(f"show({case});\n" for case in cases)
        body = "{\n" + textwrap.indent(setup + steps, "    ") + "}"
        expected = "".join(f"{str(answer).lower()}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        failures = {
            "show([1, 2] == [1, 2, 3])": "type-mismatch",
            # A struct has `==` only when its fields do.
            "show([Hold { f = |x: i32| x }] == [Hold { f = |x: i32| x }])": (
                "undefined-operator"
            ),
            "show([|x: i32| x] == [|x: i32| x])": "undefined-operator",
            # Floats are PartialEq only, and so are arrays of them.
            "show(Ask.differ([1.5], [1.5]))": "unsatisfied-bound",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_values_move_by_default(self) -> None:
        # Every case builds its texts as it runs, so each is a block on the
        # heap, and `run` fails a program that ends with a block not freed,
        # or freed twice.
        declarations = textwrap.dedent("""\
            def K := struct {};

            impl K {
                def make(n: i32): string = fmt("text{}", n);
                def eat(t: string): usize = t.utf8().len();
                def both(a: string, b: string): string = fmt("{}+{}", a, b);
                def twice(a: string): string = K.both(a, a);
                def pick(c: bool, a: string, b: string): string =
                    if (c) { a } else { b };
                def either(c: bool, a: string): usize = if (c) { K.eat(a) } else { 0 };
                def unused(a: string, b: string): string = b;
                def skip(c: bool, a: string): bool = c and K.eat(a) == 5;
                def later(a: string): string = a.concat(K.both(a, a));
                def all(n: i32): Span(string) = [K.make(n), K.make(n + 1)].span();
                def count(xs: Span(string)): usize = xs.len();
                def last(xs: Span(string)): string = xs[K.count(xs) - 1];
                def loop(n: i32, a: string): usize =
                    if (n == 0) { K.eat(a) } else { K.loop(n - 1, a) };
                def apply(f: Fn(string) -> string, a: string): string = f(a);
            }

            def Pair := struct { left: string, right: string };

            impl Pair: Display {
                def display(self): string = self.left.concat(self.right);
            }

            impl Pair {
                def first(self): string = self.left;
                def later(self): Fn() -> string = || self.left;
                def other(self): Fn() -> string = || self.right.concat("!");
            }

            def Tree := enum { Leaf, Node { left: &Tree, name: string, right: &Tree } };

            impl Tree {
                def names(self, so_far: string): string =
                    match (self) {
                        Tree.Leaf => so_far,
                        Tree.Node { left, name, right } =>
                            right.names(left.names(fmt("{}{}", so_far, name))),
                    };
                def depth(self): i32 =
                    match (self) {
                        Tree.Leaf => 0,
                        Tree.Node { left } => 1 + left.depth(),
                    };
            }
            """)
        pair = "Pair { left = K.make(1), right = K.make(2) }"
        tree = (
            "let leaf = &Tree.Leaf; let tree = Tree.Node { left = leaf,"
            " name = K.make(1), right = &Tree.Node { left = leaf, name ="
            " K.make(2), right = leaf } };"
        )
        cases = {
            # A value used twice is counted once more; its last use hands it on.
            "K.twice(K.make(1))": "text1+text1",
            "{ let a = K.make(1); let a = a.concat(a); a }": "text1text1",
            # What a branch does not use, it releases; so does an `and` whose
            # right side does not run; and a parameter nothing uses goes first.
            "K.pick(true, K.make(1), K.make(2))": "text1",
            "K.pick(false, K.make(1), K.make(2))": "text2",
            "K.either(true, K.make(1))": "5",
            "K.either(false, K.make(1))": "0",
            "K.skip(true, K.make(1))": "true",
            "K.skip(false, K.make(1))": "false",
            "K.unused(K.make(1), K.make(2))": "text2",
            # What is read out of a variable outlives a later operand that
            # hands the variable away.
            "K.later(K.make(1))": "text1text1+text1",
            "K.last(K.all(1))": "text2",
            "{ let a = K.make(1); let b = K.make(2);"
            " K.both(if (a == b) { a } else { b }, a) }": "text2+text1",
            # A loop hands its parameter on at every step.
            "K.loop(100000, K.make(7))": "5",
            # A closure owns what it captures, and its code owns its arguments.
            "{ let a = K.make(1); let f = |b: string| K.both(a, b);"
            " f(K.make(2)) }": "text1+text2",
            '{ let f = |b: string| b.concat("!"); K.both(f("a"), f("b")) }': "a!+b!",
            'K.apply(|t| t.concat("?"), K.make(4))': "text4?",
            # The parts of a value: read, bound by a pattern, or left unused.
            f"{{ let p = {pair}; p == p }}": "true",
            f"{{ let p = {pair}; K.both(p.left, p.right) }}": "text1+text2",
            f"{{ let Pair {{ left, right }} = {pair}; K.both(right, left) }}": (
                "text2+text1"
            ),
            f"{{ let Pair {{ left, right = _ }} = {pair}; left }}": "text1",
            f"{{ let _ = {pair}; 0 }}": "0",
            # A field of `self`, read by a method or by a closure it answers.
            f"{pair}.first()": "text1",
            f"{{ let f = {pair}.later(); let g = {pair}.other();"
            " K.both(f(), g()) }": "text1+text2!",
            # Each value of a format is worked out before any is spelled.
            f'{{ let p = {pair}; fmt("{{}} {{}}", p, p) }}': "text1text2 text1text2",
            f'{{ {tree} tree.names("") }}': "text1text2",
            f"{{ {tree} tree.depth() + tree.depth() }}": "2",
        }
        body = "\n".join(("{", *(f"    show({case});" for case in cases), "}"))
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # Handing a value on counts nothing: a loop that passes its text along
        # neither counts an owner of it nor gives one up.
        loop = compile_text(
            main_program("show(K.loop(3, K.make(7)))", declarations)
        ).wat
        start = loop.index('(func $"main.K.loop"')
        code = loop[start : loop.index("(func ", start + 1)]
        self.assertIn("return_call", code)
        self.assertNotIn("@retain", code)
        self.assertNotIn("@release", code)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_span_is_set_where_it_is_unless_it_is_shared(self) -> None:
        # `set` writes into a span's array when the call owns the span and
        # nothing else refers to the array, and the answer is the span where
        # it was: a loop that sets one value each time copies nothing. A span
        # that is used again afterwards is as it was. Each case ends with no
        # block left allocated.
        declarations = textwrap.dedent("""\
            def texts(n: usize): Span(string) = Span(string).make(n, |i| fmt("s{}", i));
            def all(xs: Span(string), i: usize, acc: string): string =
                if (i == xs.len()) { acc } else { all(xs, i + 1, acc.concat(xs[i])) };
            def bump(n: i32, v: Span(i32)): Span(i32) =
                if (n == 0) { v } else { bump(n - 1, v.set(0, v[0] + 1)) };
            def marked(n: usize, v: Span(string)): Span(string) =
                if (n == 0) { v } else { marked(n - 1, v.set(n - 1, v[n - 1].concat("!"))) };
            def count(n: i32, seed: u32, c: Span(i32)): Span(i32) =
                if (n == 0) {
                    c
                } else {
                    let next = seed * 1664525 + 1013904223;
                    let at = usize((next >> 8) % 4);
                    count(n - 1, next, c.set(at, c[at] + 1))
                };
            """)
        cases = {
            "bump(100000, Span(i32).make(1, |i| 0))[0]": "100000",
            "{ let v = Span(i32).make(3, |i| i32(i)); let w = v.set(0, 9); v[0] + w[0] + w[2] }": "11",
            'all(texts(3).set(1, "new"), 0, "")': "s0news2",
            # The new value is worked out before the old one is let go of.
            'all(marked(2, texts(2)), 0, "")': "s0!s1!",
            '{ let v = texts(2); let w = v.set(0, "new"); fmt("{}{}{}", all(v, 0, ""), w[0], w[1]) }': "s0s1news1",
            # A part of a span is set in the array the whole span refers to.
            'all(texts(4).subspan(1, 2).set(0, "new"), 0, "")': "news2",
            '{ let v = texts(3); all(v.subspan(1, 2).set(0, "new"), 0, "").concat(all(v, 0, "")) }': "news2s0s1s2",
            # A span used again holds a span of its own, which a later `set`
            # of the other does not rewrite: here, in a callee, in a closure.
            '{ let s = texts(2); let keep = s; let t = s.set(0, "x"); all(keep, 0, "").concat(all(t, 0, "")) }': "s0s1xs1",
            '{ let s = texts(2); let t = marked(2, s); all(s, 0, "").concat(all(t, 0, "")) }': "s0s1s0!s1!",
            '{ let s = texts(2); let t = s.set(0, "x"); let u = s.set(1, "y"); all(t, 0, "").concat(all(u, 0, "")) }': "xs1s0y",
            '{ let s = texts(2); let f = || all(s.set(0, "c"), 0, ""); f().concat(f()) }': "cs1cs1",
            '{ let empty = Span(i32).make(4, |i| 0); let first = count(1000, 1, empty); let snapshot = first; let second = count(1000, 7, first); fmt("{} {} {}", empty[0], snapshot[0], second[0]) }': "0 251 501",
            # A closure that passes what it captures on as its last call.
            '{ let v = texts(3); (|i: usize| all(v, i, ""))(1) }': "s1s2",
            '{ let v = texts(3); let f = |i: usize| all(v, i, ""); f(0).concat(f(2)) }': "s0s1s2s2",
        }
        body = "{\n" + "".join(f"    show({case});\n" for case in cases) + "}"
        printed = "".join(f"{answer}\n" for answer in cases.values())
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(main_program(body, declarations), arch), printed)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_each_way_a_review_found_a_count_lost(self) -> None:
        # One small program for each miscompile an independent review found.
        lent_part = (
            # A first field, and the bytes of a text, stand at their owner's
            # own address. At the owner's last use they are not lent: the
            # owner is released before the call.
            textwrap.dedent("""\
                def Person := struct { name: string, title: string };

                def M := struct {};

                impl M {
                    def greet(name: string): string = fmt("hello {} and {}!", fmt("{}", 12345678), name);
                    def last_arg(p: Person): string = M.greet(p.name);
                    def two(a: string, b: string): string = fmt("{}/{}", a, b);
                    def person(n: i32): Person =
                        Person { name = fmt("name-number-{}", n), title = fmt("title-number-{}", n) };
                    def count(bytes: Span(u8)): string = fmt("{}:{}", fmt("{}", 12345678), bytes[0]);
                }

                impl Person {
                    def describe(self): string = M.two(self.name, self.title);
                }
                """),
            textwrap.dedent("""\
                { show(M.last_arg(M.person(1)));
                  show(M.person(2).describe());
                  { let t = fmt("abcdefghij{}", 1); show(M.count(t.utf8())) };
                  show(fmt("abcdefghij{}", 1) == fmt("abcdefghiJ{}", 1)) }"""),
            "hello 12345678 and name-number-1!\nname-number-2/title-number-2\n12345678:97\nfalse\n",
        )
        copied_span = (
            # A span mentioned before a later operand hands it away is a copy
            # with three words of its own, which `set` may rewrite.
            textwrap.dedent("""\
                def V := struct {};

                impl V {
                    def ints(n: usize): Span(i32) = Span(i32).make(n, |i| i32(i) + 5);
                    def sum(v: Span(i32)): i32 = v[0] * 10 + v[1];
                }
                """),
            textwrap.dedent("""\
                { { let v = V.ints(2); show(V.sum((v).set(0, 100)) + V.sum(v)) };
                  { let v = V.ints(2); let k = |s: Span(i32)| V.sum(s.set(0, 100)); show(k(v) + V.sum(v)) } }"""),
            "1062\n1062\n",
        )
        untaken_block = (
            # A block kept at a match that no box of its size takes is freed
            # on entry to the arm, so the arm's last call is still the
            # function's last: a million cells go by in constant stack, and a
            # call fills the last field of a cell of another size.
            textwrap.dedent("""\
                def List(T: Type) := enum { Nil, Cons { head: T, tail: &List(T) } };

                def G := struct {};

                impl G {
                    def build(n: i32, acc: &List(i32)): &List(i32) =
                        if (n == 0) { acc } else { G.build(n - 1, &List.Cons { head = n, tail = acc }) };
                    for[T: Type]
                    def len(xs: &List(T), acc: i32): i32 =
                        match (xs) {
                            List.Nil => acc,
                            List.Cons { head = _, tail } => G.len(tail, acc + 1),
                        };
                    def widen(xs: &List(i32), acc: &List(i64)): &List(i64) =
                        match (xs) {
                            List.Nil => acc,
                            List.Cons { head, tail } =>
                                G.widen(tail, &List.Cons { head = i64(head), tail = acc }),
                        };
                    def map64(xs: &List(i32)): &List(i64) =
                        match (xs) {
                            List.Nil => &List.Nil,
                            List.Cons { head, tail } =>
                                &List.Cons { head = i64(head), tail = G.map64(tail) },
                        };
                }
                """),
            textwrap.dedent("""\
                { show(G.len(G.widen(G.build(1000000, &List.Nil), &List.Nil), 0));
                  show(G.len(G.map64(G.build(1000000, &List.Nil)), 0)) }"""),
            "1000000\n1000000\n",
        )
        number_first = (
            # A number read out of `self` first leaves the rest for the
            # operands after it.
            textwrap.dedent("""\
                def Acct := struct { id: i32, name: string };

                def M := struct {};

                impl M {
                    def mk(n: i32): Acct = Acct { id = n, name = fmt("account-number-{}", n) };
                    def numbered(n: i32, t: string): string = fmt("{}:{}", n, t);
                }

                impl Acct {
                    def shown(self): string = M.numbered(self.id, self.name);
                }
                """),
            "show(M.mk(2).shown())",
            "2:account-number-2\n",
        )
        modes = {
            "a part of a value at its last use, lent": lent_part,
            "a span copied where its variable stands": copied_span,
            "a kept block no box takes": untaken_block,
            "a number read before the rest": number_first,
        }
        for mode, (declarations, body, printed) in modes.items():
            for arch in ARCHES:
                with self.subTest(mode=mode, arch=arch):
                    self.assertEqual(
                        run(main_program(body, declarations), arch), printed
                    )
        # A variable whose boxes a method or an index reads through is read
        # where it stands, whether a later statement uses it last or a later
        # operand does: nothing counts an owner of it.
        program = main_program(
            "{ let a = &&[1, 2, 3]; show(a.len()); show(a[a.len() - 1]) }"
        )
        self.assertEqual(run(program), "3\n3\n")
        main = next(
            f
            for f in compile_text(program).wat.split("(func ")
            if f.startswith('$"main.main"')
        )
        self.assertNotIn("@retain", main)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_random_programs_print_what_they_must(self) -> None:
        # Forty random expressions a program over texts, spans, lists and a
        # struct, each made with the text it must print. Before the fixes
        # above, each of these seeds printed something else or lost a block;
        # `tests/fuzz.py SEED ROUNDS` runs as many more as wanted.
        for seed in (6, 8, 12):
            declarations, body, printed = fuzz.program(seed, 40)
            with self.subTest(seed=seed):
                self.assertEqual(run(main_program(body, declarations)), printed)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_box_with_one_owner_is_reused(self) -> None:
        # Each case ends with no block left allocated, whether the boxes it
        # takes apart have one owner, and are reused, or several, and are not.
        declarations = textwrap.dedent("""\
            def List := enum { Nil, Cons { head: i32, tail: &List } };

            def Tree := enum { Leaf, Node { left: &Tree, name: string, right: &Tree } };

            def build(n: i32, acc: &List): &List =
                if (n == 0) { acc } else { build(n - 1, &List.Cons { head = n, tail = acc }) };

            def map(xs: &List): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { head, tail } => &List.Cons { head = head * 10, tail = map(tail) },
                };

            def sum(xs: &List, acc: i32): i32 =
                match (xs) {
                    List.Nil => acc,
                    List.Cons { head, tail } => sum(tail, acc + head),
                };

            def shared(xs: &List): i32 = sum(map(xs), 0) + sum(xs, 0);

            def tails(xs: &List): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { tail } => tail,
                };

            def firsts(xs: &List): &List =
                match (xs) {
                    List.Cons { head, tail = _ } => &List.Cons { head = head, tail = &List.Nil },
                    _ => &List.Nil,
                };

            def rename(tree: &Tree, to: string): &Tree =
                match (tree) {
                    Tree.Leaf => &Tree.Leaf,
                    Tree.Node { left, name = _, right } =>
                        &Tree.Node { left = rename(left, to), name = to, right = rename(right, to) },
                };

            def names(tree: &Tree, so_far: string): string =
                match (tree) {
                    Tree.Leaf => so_far,
                    Tree.Node { left, name, right } => names(right, names(left, so_far).concat(name)),
                };

            def sets(n: i32, xs: Span(string)): Span(string) =
                if (n == 0) { xs } else { sets(n - 1, xs.set(usize(n - 1), fmt("t{}", n))) };

            def join(xs: Span(string), i: usize, acc: string): string =
                if (i == xs.len()) { acc } else { join(xs, i + 1, acc.concat(xs[i])) };
            """)

        def node(name: str) -> str:
            return f'&Tree.Node {{ left = &Tree.Leaf, name = fmt("{name}{{}}", 1), right = &Tree.Leaf }}'

        cases = {
            "sum(map(build(5, &List.Nil)), 0)": "150",
            "shared(build(5, &List.Nil))": "165",
            "{ let xs = build(4, &List.Nil); sum(map(xs), 0) + sum(map(xs), 0) }": "200",
            "sum(tails(build(5, &List.Nil)), 0)": "14",
            "sum(firsts(build(5, &List.Nil)), 0)": "1",
            f'names(rename(&Tree.Node {{ left = {node("a")}, name = fmt("b{{}}", 2), right = {node("c")} }}, fmt("x{{}}", 0)), "")': "x0x0x0",
            f'{{ let t = {node("a")}; names(rename(t, "z"), "").concat(names(t, "")) }}': "za1",
            '{ let xs = Span(string).make(3, |i| fmt("s{}", i)); join(sets(3, xs), 0, "") }': "t1t2t3",
            '{ let xs = Span(string).make(3, |i| fmt("s{}", i)); join(sets(2, xs), 0, "").concat(join(xs, 0, "")) }': "t1t2s2s0s1s2",
            '{ let xs = Span(string).make(4, |i| fmt("s{}", i)); join(xs.subspan(1, 2).set(0, "new"), 0, "").concat(join(xs, 0, "")) }': "news2s0s1s2s3",
        }
        body = "{\n" + "".join(f"    show({case});\n" for case in cases) + "}"
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_box_is_rebuilt_where_it_was_taken_apart(self) -> None:
        # A box with one owner is rebuilt in its own block, and a call whose
        # answer fills its last field writes it there itself, as a tail call:
        # `ones` walks a million cells in constant stack. Each case ends with
        # no block left allocated.
        declarations = textwrap.dedent("""\
            def List := enum { Nil, Cons { head: i32, tail: &List } };

            def Node := struct { left: Option(&Node), key: i32, right: Option(&Node) };

            def build(n: i32, acc: &List): &List =
                if (n == 0) { acc } else { build(n - 1, &List.Cons { head = n, tail = acc }) };
            def eat(xs: &List, acc: i32): i32 =
                match (xs) {
                    List.Nil => acc,
                    List.Cons { head, tail } => eat(tail, acc + head),
                };
            def ones(xs: &List): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { head = _, tail } => &List.Cons { head = 1, tail = ones(tail) },
                };
            def keep_if(xs: &List, keep: bool): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { head, tail } =>
                        if (keep) { &List.Cons { head = head + 10, tail = tail } } else { tail },
                };
            def check(xs: &List, look: bool): bool =
                match (xs) {
                    List.Nil => false,
                    List.Cons { head, tail } =>
                        look and eat(&List.Cons { head = head, tail = tail }, 0) > 5,
                };
            def twin(xs: &List): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { head, tail } =>
                        &List.Cons { head = head, tail = &List.Cons { head = head, tail = tail } },
                };
            def total(xs: &List): &List =
                match (xs) {
                    List.Nil => &List.Nil,
                    List.Cons { head, tail } => &List.Cons { head = eat(tail, head), tail = &List.Nil },
                };
            def insert(tree: Option(&Node), key: i32): Option(&Node) =
                match (tree) {
                    Option.None =>
                        Option.Some { value = &Node { left = Option.None, key = key, right = Option.None } },
                    Option.Some { value } => inserted(value, key),
                };
            def inserted(node: &Node, key: i32): Option(&Node) =
                match (node) {
                    Node { left, key = at, right } =>
                        if (key < at) {
                            Option.Some { value = &Node { left = insert(left, key), key = at, right = right } }
                        } else {
                            Option.Some { value = &Node { left = left, key = at, right = insert(right, key) } }
                        },
                };
            def fill(n: i32, tree: Option(&Node)): Option(&Node) =
                if (n == 0) { tree } else { fill(n - 1, insert(tree, (n * 37) % 101)) };
            def keys(tree: Option(&Node), so_far: i32): i32 =
                match (tree) {
                    Option.None => so_far,
                    Option.Some { value } => keys_of(value, so_far),
                };
            def keys_of(node: &Node, so_far: i32): i32 =
                match (node) {
                    Node { left, key, right } => keys(right, keys(left, so_far) * 3 % 1000003 + key),
                };
            """)
        cases = {
            "eat(ones(build(1000000, &List.Nil)), 0)": "1000000",
            "eat(keep_if(build(3, &List.Nil), true), 0)": "16",
            "eat(keep_if(build(3, &List.Nil), false), 0)": "5",
            "if (check(build(3, &List.Nil), true)) { 1 } else { 0 }": "1",
            "if (check(build(3, &List.Nil), false)) { 1 } else { 0 }": "0",
            "eat(twin(build(2, &List.Nil)), 0)": "4",
            "eat(total(build(4, &List.Nil)), 0)": "10",
            "keys(fill(100, Option.None), 0)": "642264",
        }
        shows = "".join(f"show({case});\n" for case in cases)
        body = "{\n" + textwrap.indent(shows, "    ") + "}"
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_memory_values_are_passed_where_they_are(self) -> None:
        declarations = textwrap.dedent("""\
            def Pt := struct { x: i32, y: i32 };

            def Named := struct { name: string, at: Pt };

            def C := struct {};

            impl C {
                def inner(p: Pt): i32 = p.x * 10 + p.y;
                def outer(p: Pt): i32 = C.inner(p) + 1;
                def deep(n: i32, p: Pt): i32 = if (n == 0) { C.inner(p) } else { C.deep(n - 1, p) + 0 };
                def loop(n: i32, p: Pt): i32 = if (n == 0) { C.inner(p) } else { C.loop(n - 1, p) };
                def swap(n: i32, a: Pt, b: Pt): i32 =
                    if (n == 0) { a.x * 10 + b.x } else { C.swap(n - 1, b, a) };
                def grow(n: i32, p: Pt): i32 =
                    if (n == 0) { p.x } else { C.grow(n - 1, Pt { x = p.x + 1, y = n }) };
                def mixed(n: i32, kept: Named, other: Named): usize =
                    if (n == 0) { kept.name.utf8().len() + other.name.utf8().len() }
                    else { C.mixed(n - 1, kept, Named { name = fmt("{}!", other.name), at = other.at }) };
                def first(a: Pt, b: string): usize = C.second(b, a);
                def second(b: string, a: Pt): usize = b.utf8().len() + usize(a.x);
                def later(f: Fn(Pt, Pt) -> i32, a: Pt, b: Pt): i32 = f(b, a);
                def hello(n: i32): usize = C.second("hello", Pt { x = n, y = 0 });
                def greet(n: i32): usize = C.size("hi");
                def size(text: string): usize = text.utf8().len();
            }
            """)
        setup = "let p = Pt { x = 1, y = 2 };\nlet q = Pt { x = 3, y = 4 };\n"
        cases = {
            # A call reads a value where its caller has it; so does a deep one.
            "C.outer(p)": "13",
            "C.deep(1000, p)": "12",
            # A loop hands its parameter on, in the frame it reuses.
            "C.loop(100000, p)": "12",
            # A tail call moves what would not outlive its caller's frame:
            # parameters that change places, and values made on the way.
            "C.swap(0, p, q)": "13",
            "C.swap(1, p, q)": "31",
            "C.swap(2, p, q)": "13",
            "C.swap(100001, p, q)": "31",
            "C.grow(100000, p)": "100001",
            'C.mixed(3, Named { name = "kept", at = p }, Named { name = "o", at = q })': "8",
            'C.first(p, fmt("{}", 12345))': "6",
            "C.later(|a, b| a.x * 10 + b.x, p, q)": "31",
            "p.x + q.y": "5",
            "C.hello(4)": "9",
            "C.greet(4)": "2",
        }
        steps = setup + "".join(f"show({case});\n" for case in cases)
        body = "{\n" + textwrap.indent(steps, "    ") + "}"
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        wat = compile_text(program).wat

        def code(name: str) -> str:
            start = wat.index(f'(func $"main.C.{name}"')
            end = wat.find("(func ", start + 1)
            return wat[start : end if end > 0 else len(wat)]

        # Nothing is copied to pass a value on, in a call or in a loop; a
        # tail call that changes a value's place copies it.
        self.assertNotIn("memory.copy", code("outer"))
        self.assertNotIn("memory.copy", code("deep"))
        self.assertNotIn("memory.copy", code("loop"))
        self.assertIn("return_call", code("loop"))
        self.assertIn("memory.copy", code("swap"))
        # A function with no frame passes what it is given, which is in
        # the module's data or in an older frame, as it is.
        self.assertNotIn("memory.copy", code("greet"))
        self.assertIn("memory.copy", code("hello"))

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_spans_are_made(self) -> None:
        declarations = textwrap.dedent("""\
            def Pt := struct { x: i32, y: i32 };

            def squares(n: usize): Span(i32) = Span(i32).make(n, |i| i32(i * i));

            def joined(a: Span(i32), b: Span(i32)): Span(i32) =
                Span(i32).make(
                    a.len() + b.len(),
                    |i| if (i < a.len()) { a[i] } else { b[i - a.len()] },
                );

            def sum(xs: Span(i32), at: usize, total: i32): i32 =
                if (at == xs.len()) { total } else { sum(xs, at + 1, total + xs[at]) };

            def texts(n: usize): Span(string) = Span(string).make(n, |i| fmt("t{}", i));
            """)
        cases = {
            # A span of a length worked out as the program runs, each value
            # what the closure answers for its index.
            "squares(5)[4]": "16",
            "squares(5).len()": "5",
            "squares(0).len()": "0",
            "sum(squares(100000), 0, 0)": "216474736",
            "sum(joined(squares(3), squares(4)), 0, 0)": "19",
            "joined(squares(3), squares(4)) == [0, 1, 4, 0, 1, 4, 9].span()": "true",
            # Values that hold blocks, values in memory, and values of nothing.
            "texts(3)[2]": "t2",
            'texts(2) == ["t0", "t1"].span()': "true",
            "Span(Pt).make(3, |i| Pt { x = i32(i), y = 2 })[1] == Pt { x = 1, y = 2 }": "true",
            "Span(unit).make(3, |i| ()).len()": "3",
            "Span(Span(i32)).make(3, |i| squares(i + 1))[2][2]": "4",
            # The closure may be any, and hold what it likes.
            "{ let k = 10; Span(i32).make(4, |i: usize| i32(i) + k)[3] }": "13",
            "{ let f = |i: usize| i32(i) * 2; Span(i32).make(3, f)[2] + f(1) }": "6",
        }
        body = "{\n" + "".join(f"    show({case});\n" for case in cases) + "}"
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # An index past the end traps, as on any span, and so does a count
        # of more bytes than a memory can hold.
        for body in (
            "show(squares(3)[3])",
            "show(Span(i64).make(4294967295, |i| 0).len())",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body, declarations))
        failures = {
            "show(squares(3).make(1, |i| 0).len())": "argument-count",
            "show(Span(i32).make(3).len())": "argument-count",
            "show(Span(i32).make(3, 0).len())": "type-mismatch",
            "show(Span(i32).make(3, |i| true).len())": "type-mismatch",
            'show(Span(i32).make("3", |i| 0).len())': "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_const_parameters(self) -> None:
        declarations = textwrap.dedent("""\
            def n: usize = 1000;

            def Label := trait {
                def label(self): string;
            };

            impl i32: Label {
                def label(self): string = fmt("<{}>", self);
            }

            # Every array of things with labels, whatever its length.
            for[T: Label, n: usize]
            impl Arr(T, n): Label {
                def label(self): string = labels(self, 0, fmt("{}:", n));
            }

            for[T: Label, n: usize]
            def labels(values: Arr(T, n), at: usize, so_far: string): string =
                if (at == n) { so_far }
                else { labels(values, at + 1, fmt("{} {}", so_far, values[at].label())) };

            for[n: usize]
            def sum(values: Arr(i32, n)): i32 = sum_from(values, 0);

            for[n: usize]
            def sum_from(values: Arr(i32, n), at: usize): i32 =
                if (at == n) { 0 } else { values[at] + sum_from(values, at + 1) };

            for[m: usize]
            def twice(values: Arr(i32, m)): i32 = sum(values) * 2;

            for[T: Type, n: usize]
            def first(values: Arr(T, n)): T = values[0];

            for[n: usize]
            def same(values: Arr(i32, n)): Arr(i32, n) = values;

            for[n: usize]
            def double(values: Arr(i32, n)): usize = n * 2;

            for[n: usize]
            def later(values: Arr(i32, n), by: usize): usize = (|i: usize| i + n)(by);

            for[n: usize]
            def hidden(values: Arr(i32, n), n: i32): i32 = { let n = n + 1; n };

            for[n: usize]
            def unread(): usize = n;

            def outer(): usize = n;

            def Matrix(T: Type, rows: usize, cols: usize) := struct { cells: Arr(Arr(T, cols), rows) };

            for[T: Type, rows: usize, cols: usize]
            impl Matrix(T, rows, cols) {
                def size(self): usize = rows * cols;
                def row(self, at: usize): Arr(T, cols) = self.cells[at];
            }
            """)
        setup = textwrap.dedent("""\
            let m = Matrix { cells = [[1, 2, 3], [4, 5, 6]] };
            let none: Arr(i32, 0) = [];
            """)
        cases = {
            # An impl and a function for every length, the length read off the
            # argument; an array of arrays goes through the same impl twice.
            "[1, 2, 3].label()": "3: <1> <2> <3>",
            "[[1], [2]].label()": "2: 1: <1> 1: <2>",
            "sum([4, 5])": "9",
            "sum([1, 2, 3, 4])": "10",
            "sum(none)": "0",
            "twice([1, 2, 3])": "12",
            'first(["a", "b"])': "a",
            # A const parameter as a value: in a body, in a closure, and under
            # a parameter or a `let` of its name.
            "double(none)": "0",
            "double([1, 2, 3])": "6",
            "later([1, 2], 40)": "42",
            "hidden([0, 0, 0], 1)": "2",
            # A const of the module is a value there; a const parameter of
            # the same name comes first where it is declared.
            "outer()": "1000",
            # A struct with const parameters, and the equality it has.
            "m.size()": "6",
            "m.row(1)[2]": "6",
            "m == m": "true",
            "m == Matrix { cells = [[1, 2, 3], [4, 5, 7]] }": "false",
            # An array is Eq and Pod by impls the prelude writes for every length.
            "[1, 2].cast(u64)": "8589934593",
        }
        shows = "".join(f"show({case});\n" for case in cases)
        body = "{\n" + textwrap.indent(setup + shows, "    ") + "}"
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # A function is lowered once for each length it is used at.
        wat = compile_text(program).wat
        for name in ("main.sum<2>", "main.sum<4>", "main.double<3>"):
            with self.subTest(name=name):
                self.assertIn(f'(func $"{name}"', wat)
        failures = {
            # A const parameter takes a length and a type parameter a type.
            "{ let m: Matrix(i32, i32, 1) = Matrix { cells = [[1]] }; }": (
                "type-mismatch"
            ),
            "{ let p: Option(3) = Option.None; }": "type-mismatch",
            "{ let m: Matrix(i32, k, 1) = Matrix { cells = [[1]] }; }": (
                "missing-symbol"
            ),
            "{ let a: Arr(i32, k) = [1]; }": "missing-symbol",
            # A length is read off the arguments or the expected result, and
            # is one length.
            "show(unread())": "cannot-infer",
            "{ let a: Arr(i32, 2) = same([1, 2, 3]); }": "type-mismatch",
            "show(sum([1.5]))": "type-mismatch",
            "show([true].label())": "missing-method",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)
        declared = {
            # In its own body a const parameter is no number in particular.
            "for[n: usize] def f(): Arr(i32, n) = [1, 2];": "type-mismatch",
            "for[n: usize, m: usize] def f(a: Arr(i32, n)): Arr(i32, m) = a;": (
                "type-mismatch"
            ),
            # It is a usize, it is used, and it has a name of its own.
            "def S(n: i32) := struct { a: Arr(i32, n) };": "type-mismatch",
            "def S := struct {}; for[n: usize] impl S { def f(): unit = (); }": (
                "unconstrained-type-parameter"
            ),
            "for[n: usize, n: usize] def f(): unit = ();": "duplicate-name",
            # An impl for every length takes in the impl for one.
            "def Tr := trait { def f(self): usize; };"
            " for[n: usize] impl Arr(i32, n): Tr { def f(self): usize = n; }"
            " impl Arr(i32, 3): Tr { def f(self): usize = 0; }": "overlapping-impls",
        }
        for text, id_ in declared.items():
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(f"def main(): unit = (); {text}")
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_pod_and_casts(self) -> None:
        declarations = textwrap.dedent("""\
            def Rgba := struct { r: u8, g: u8, b: u8, a: u8 };

            def Pair := struct { low: u32, high: u32 };

            for[T: Pod]
            def bits(value: T): u64 = value.cast(u64);

            for[T: Pod]
            def halves(value: T): Arr(u32, 2) = value.cast(Arr(u32, 2));
            """)
        setup = textwrap.dedent("""\
            let one: f64 = 1.0;
            let tenth: f32 = 0.1;
            let packed: u32 = 4278255360;
            let raw: u64 = 4607182418800017408;
            let byte: u8 = 200;
            let colour = packed.cast(Rgba);
            let quad: Arr(u8, 4) = [0, 255, 0, 255];
            """)

        def after_setup(steps: str) -> str:
            return "{\n" + textwrap.indent(setup + steps, "    ") + "}"

        cases = {
            # A float and the integer of its bits, each way.
            "one.cast(u64)": "4607182418800017408",
            "tenth.cast(u32)": "1036831949",
            "raw.cast(f64)": "1",
            "(-one).cast(i64)": "-4616189618054758400",
            # Two integers of one size, where a narrow one fills its i32 anew.
            "byte.cast(i8)": "-56",
            "Pod.cast(byte, i8)": "-56",
            "byte.cast(i8).cast(u8)": "200",
            "(-1).cast(u32)": "4294967295",
            # A number and a value in memory, each way, and two values in
            # memory, which share their bytes. The least byte comes first.
            "colour.g": "255",
            "colour.b": "0",
            "colour.cast(u32)": "4278255360",
            "colour.cast(Arr(u8, 4))[3]": "255",
            "[1, 2].cast(i64)": "8589934593",
            "raw.cast(Pair).high": "1072693248",
            "{ x = tenth, y = tenth }.cast(Arr(u32, 2))[1]": "1036831949",
            "[byte, byte].cast(u16)": "51400",
            "[[1, 2], [3, 4]].cast(Arr(i32, 4))[2]": "3",
            "colour == quad.cast(Rgba)": "true",
            # Nothing is as large as nothing.
            "{ let none: Arr(i32, 0) = []; none.cast(Arr(u8, 0)).len() }": "0",
            # A type parameter that is Pod casts as what it stands for.
            "bits(one)": "4607182418800017408",
            "halves(raw)[1]": "1072693248",
        }
        body = after_setup("".join(f"show({case});\n" for case in cases))
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        failures = {
            # Every byte is kept, so the sizes are equal; they are known
            # where a generic function is lowered.
            "show(one.cast(u32))": "size-mismatch",
            "show(byte.cast(Arr(u8, 2)))": "size-mismatch",
            "show(bits(tenth))": "size-mismatch",
            # Only Pod types cast, and only to Pod types.
            "show(one.cast(bool))": "unsatisfied-bound",
            "show(true.cast(u8))": "missing-method",
            'show("text".cast(Arr(u32, 3)))': "missing-method",
            # A cast's one argument is the type it casts to.
            "show(one.cast())": "argument-count",
            "show(one.cast(u64, u64))": "argument-count",
            "show(one.cast(u64, 1))": "argument-count",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(after_setup(f"{body}\n"), declarations))
            self.assertEqual(raised.exception.id, id_)
        # A struct with no type parameters, or a record, is Pod when every
        # field is and no byte of it is padding. An impl that says a type is
        # Pod is held to that rule.
        claims = {
            "def S := struct { a: u32, flag: bool };\nimpl S: Pod {}": "not-pod",
            "def S := struct { a: u8, b: u32 };\nimpl S: Pod {}": "not-pod",
            "def S := struct { a: u32, b: u8 };\nimpl S: Pod {}": "not-pod",
            "def S := struct { name: string };\nimpl S: Pod {}": "not-pod",
            "def S(T: Pod) := struct { a: T };\nfor[T: Pod]\nimpl S(T): Pod {}": "not-pod",
            "def E := enum { A, B };\nimpl E: Pod {}": "not-pod",
            "def S := struct { a: u8, b: u32 };\ndef f(s: S): u64 = s.cast(u64);": "missing-method",
            "def f(r: { a: u8, b: u32 }): u64 = r.cast(u64);": "missing-method",
            "def f(r: { a: u32, b: bool }): u64 = r.cast(u64);": "missing-method",
        }
        for text, id_ in claims.items():
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(f"def main(): unit = ();\n{text}")
            self.assertEqual(raised.exception.id, id_)
        # A record of type parameters is Pod or not at the parameters, where
        # one takes no room, and a bound proved there is not proved again at
        # each type they stand for, through a signature, a field or an impl's
        # supertrait: here `{ a: T, b: i8 }` is Pod at T = i32, though it has
        # a gap there. A cast checks its sizes again where it meets closed
        # types.
        compile_text(
            textwrap.dedent("""\
                def NeedsPod(T: Pod) := struct { x: T };
                def W(T: Pod) := struct { r: NeedsPod({ a: T, b: i8 }) };
                def Foo := trait: Pod { def foo(self): i32 = 1; };
                for[T: Pod]
                impl { a: T, b: i8 }: Foo {}
                for[T: Pod]
                def wrap(x: T): W(T) = W { r = NeedsPod { x = { a = x, b = 2 } } };
                for[T: Pod]
                def bare(x: T): NeedsPod({ a: T, b: i8 }) = NeedsPod { x = { a = x, b = 2 } };
                def main(): unit = {
                    let w = wrap(1);
                    let n = bare(1);
                    let r: { a: i32, b: i8 } = { a = 1, b = 2 };
                    let f = r.foo();
                    ()
                };
                """)
        )

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_consts(self) -> None:
        declarations = textwrap.dedent("""\
            # A full turn.
            def tau: f64 = 6.283185307179586;

            def powers: Arr(u64, 4) = [1, 10, 100, 18446744073709551615];

            def grid: Arr(Arr(i8, 3), 2) = [[1, -2, 3], [-4, 5, -128]];

            def origin: { x: f32, y: f32 } = { x = 1.5, y = -2.25 };

            def marks: Arr({ at: u16, weight: i16 }, 2) =
                [{ at = 7, weight = -3 }, { weight = 9, at = 65535 }];

            def small: u8 = 200;

            def least: i64 = -9223372036854775808;

            def width: usize = 4096;

            def none: Arr(f64, 0) = [];

            def Use := struct {};

            impl Use {
                def sum(index: usize, total: u64): u64 =
                    if (index == 3) { total } else { Use.sum(index + 1, total + powers[index]) };
                def shadowed(small: i32): i32 = small;
                for[T: Display]
                def scaled(value: T): string = fmt("{}x{}", value, small);
            }
            """)
        cases = {
            "tau": "6.283185307179586",
            "powers[3]": "18446744073709551615",
            "Use.sum(0, 0)": "111",
            "grid[1][2]": "-128",
            "grid[0].span()[1]": "-2",
            "origin.x + origin.y": "-0.75",
            "marks[0].weight": "-3",
            "marks[1].at": "65535",
            "small": "200",
            "least": "-9223372036854775808",
            "width": "4096",
            "none.len()": "0",
            "powers == [1, 10, 100, 18446744073709551615]": "true",
            # A const is read where it is: the same bytes every time.
            "powers.cast(Arr(u8, 32))[8]": "10",
            # A parameter, a `let` or a closure's own name comes first, and a
            # closure reads a const without holding a copy.
            "Use.shadowed(3)": "3",
            "{ let small = 1; small }": "1",
            "{ let add = |i: usize| powers[i] + u64(small); add(1) }": "210",
            "Use.scaled(2)": "2x200",
        }
        body = "\n".join(("{", *(f"    show({case});" for case in cases), "}"))
        expected = "".join(f"{answer}\n" for answer in cases.values())
        program = main_program(body, declarations)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # A const that is never read costs nothing, and one that is read is
        # in the module's data once.
        wat = compile_text(main_program("show(powers[1])", declarations)).wat
        self.assertEqual(wat.count("\\ff\\ff\\ff\\ff\\ff\\ff\\ff\\ff"), 1)
        failures = {
            # For now a const is a literal, and its type is Pod.
            "def x: i32 = 1 + 2;": "not-constant",
            "def x: Arr(i32, 2) = [1, i32(2)];": "not-constant",
            "def x: f64 = tau;": "not-constant",
            "def x: bool = true;": "not-pod",
            'def x: string = "text";': "not-pod",
            "def x: Span(i32) = [1, 2];": "not-pod",
            "def x: { a: u8, b: u32 } = { a = 1, b = 2 };": "not-pod",
            # It is checked against its type as any literal is, used or not.
            "def x: u8 = 256;": "literal-out-of-range",
            "def x: Arr(i32, 2) = [1, 2, 3];": "type-mismatch",
            "def x: f64 = 1;": "type-mismatch",
            "def x: { a: i32 } = { b = 1 };": "type-mismatch",
            "def x: i32 = 1; def x: i32 = 2;": "duplicate-name",
        }
        for text, id_ in failures.items():
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(f"def tau: f64 = 6.28; def main(): unit = (); {text}")
            self.assertEqual(raised.exception.id, id_)
        # A module exports a const by name, and another imports it.
        files = {
            "tables.snail": """\
                export { powers, last }
                def powers: Arr(i32, 3) = [1, 10, 100];
                def hidden: i32 = 7;
                def last(): i32 = powers[2] + hidden;
                """,
            "main.snail": """\
                import { tables { powers, last } }
                def hidden: i32 = 1000;
                def main(): i32 = powers[1] + last() + hidden;
                """,
        }
        self.assertEqual(execute(compile_files(files)), "1117")
        mistakes = {
            "import { tables { hidden } } def main(): unit = ();": "missing-symbol",
            "export { nothing } def main(): unit = ();": "missing-symbol",
            "import { tables { powers } } def powers: i32 = 1; def main(): unit = ();": "duplicate-name",
        }
        for main, id_ in mistakes.items():
            with self.subTest(main=main), self.assertRaises(UserError) as raised:
                compile_files({**files, "main.snail": main})
            self.assertEqual(raised.exception.id, id_)
        # A name that is not declared is reported where it is exported, and
        # one that is not exported where it is imported.
        with self.assertRaises(UserError) as raised:
            compile_text("export { main, nothing }\ndef main(): unit = ();")
        self.assertEqual(raised.exception.loc.span.beg.column, len("export { main, "))
        main = "import { tables { powers, hidden } }\ndef main(): unit = ();"
        with self.assertRaises(UserError) as raised:
            compile_files({**files, "main.snail": main})
        self.assertEqual(
            raised.exception.loc.span.beg.column, len("import { tables { powers, ")
        )

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_span_index_is_checked(self) -> None:
        program = "def main(): i32 = { let a = [1].span(); a[1] };"
        with self.assertRaises(subprocess.CalledProcessError):
            execute(compile_text(program))

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_subspans(self) -> None:
        def program(main: str) -> str:
            return f"def main(): i32 = {{ let a = [1, 2, 3, 4, 5].span(); {main} }};"

        cases = (
            (
                "let b = a.subspan(1, 3); b[0] * 100 + b[2] * 10 + i32(b.len())",
                "243",
            ),
            ("let b = a.subspan(1, 3).subspan(2, 1); b[0]", "4"),
            ("i32(a.subspan(5, 0).len())", "0"),
            ("let b = a.subspan(0, 5); if (b == a) { 1 } else { 0 }", "1"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                self.assertEqual(execute(compile_text(program(main))), expected)
        for main in ("a.subspan(1, 3)[3]", "a.subspan(6, 0)[0]", "a.subspan(2, 4)[0]"):
            with (
                self.subTest(main=main),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                execute(compile_text(program(main)))

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_records_arrays_and_specializations(self) -> None:
        cases = (
            (
                "def main(): i32 = [4, 8][1];",
                "8",
            ),
            (
                "def first(xs: Span(i32)): i32 = xs[0]; def main(): i32 = { let a = [4, 8, 15].span(); a[2] + i32(a.len()) };",
                "18",
            ),
            (
                "def first(xs: Span(i32)): i32 = xs[0]; def main(): i32 = i32([4, 8].len());",
                "2",
            ),
            (
                "def first(xs: Span(i32)): i32 = xs[0]; def main(): i32 = first([7, 9].span());",
                "7",
            ),
            (
                "def first(xs: Span(i32)): i32 = xs[0]; def main(): i32 = { let a: Arr(i32, 0) = []; i32(a.len()) };",
                "0",
            ),
            (
                'def first(xs: Span(i32)): i32 = xs[0]; def main(): i32 = i32("héllo".utf8().len());',
                "6",
            ),
            (
                "def main(): i32 = (if (true) { {b=2, a=1} } else { {a=3, b=4} }).a;",
                "1",
            ),
            (
                "def Box(T: Type) := struct { value: T }; for[T: Type] impl Box(T) { def get(self): T = self.value; def copy(self, value: T): Box(T) = Box(T) {value=value}; } def main(): i32 = Box {value=1}.copy(2).get();",
                "2",
            ),
            (
                "for[T: Type] def id(x: T): T = x; def main(): i32 = { let first = id(4); if (id(true)) { first } else { 0 } };",
                "4",
            ),
            (
                "def Pair := struct { left: i32, right: i32 }; impl Pair { def sum(self): i32 = self.left + self.right; } def main(): i32 = Pair {right=4, left=3}.sum();",
                "7",
            ),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(execute(compile_text(text)), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_traits_and_impls(self) -> None:
        shapes = textwrap.dedent("""\
            def Shape := trait {
                def area(self): i32;
                def twice(self): i32 = self.area() * 2;
            };
            def Describe := trait {
                def size(self): i32;
            };
            def Square := struct { side: i32 };
            def Rect := struct { w: i32, h: i32 };
            def Box(T: Shape) := struct { value: T };
            impl Square: Shape {
                def area(self): i32 = self.side * self.side;
            }
            impl Rect: Shape {
                def area(self): i32 = self.w * self.h;
            }
            impl Rect {
                def square(side: i32): Rect = Rect { w = side, h = side };
                # The type's own method wins over the trait's.
                def twice(self): i32 = 7;
            }
            # A blanket impl: every Shape describes itself.
            for[T: Shape]
            impl T: Describe {
                def size(self): i32 = self.area() + 1;
            }
            for[T: Shape]
            impl Box(T) {
                def area(self): i32 = self.value.area();
            }
            def Sized := trait: Shape {};
            impl Square: Sized {}
            for[S: Shape]
            def total(shape: S): i32 = shape.twice();
            for[S: Sized]
            def sized(shape: S): i32 = shape.area() + 1;
            """)
        cases = (
            # A bound of a trait gives its supertraits' methods too.
            ("def main(): i32 = sized(Square { side = 2 });", "5"),
            ("def main(): i32 = total(Square { side = 3 });", "18"),
            ("def main(): i32 = Rect.square(2).twice();", "7"),
            ("def main(): i32 = total(Rect.square(2));", "8"),
            (
                "def main(): i32 = Box { value = Rect { w = 2, h = 5 } }.area();",
                "10",
            ),
            ("def main(): i32 = Square { side = 2 }.size() * 2;", "10"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                self.assertEqual(execute(compile_text(shapes + main)), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_enums_and_match(self) -> None:
        enums = textwrap.dedent("""\
            def Color := enum {
                Red,
                Green,
                Rgb { r: i32, g: i32, b: i32 },
            };
            def List(T: Type) := enum { Empty, Cons { head: T, tail: &List(T) } };
            def Point := struct { x: i32, y: i32 };
            for[T: Type]
            impl List(T) {
                def length(self): i32 =
                    match (self) {
                        List.Empty => 0,
                        List.Cons { tail } => 1 + tail.length(),
                    };
            }
            impl Color {
                def score(self): i32 =
                    match (self) {
                        Color.Red => 1,
                        Color.Green => (2 | 8),
                        Color.Rgb { r, g = 0, b } => r + b,
                        Color.Rgb { r, g } => r * g,
                    };
                def warmth(self): i32 =
                    match (self) {
                        Self.Red => 9,
                        Self.Rgb { r, g = 0 } => r,
                        _ => 0,
                    };
            }
            impl Point {
                def flipped(self): Self = match (self) { Self { x, y } => Self { x = y, y = x } };
            }
            def at(p: Point): i32 =
                match (p) {
                    Point { x = 0, y } => y,
                    Point { x, y = 1 } => x * 10,
                    _ => -1,
                };
            """)
        cases = (
            (
                "List.Cons { head = 1, tail = &List.Cons { head = 2, tail = &List(i32).Empty } }.length()",
                "2",
            ),
            ("{ let empty: List(bool) = List.Empty; empty.length() }", "0"),
            ("Color.Red.score()", "1"),
            ("Color.Green.score()", "10"),
            ("Color.Rgb { r = 2, g = 0, b = 5 }.score()", "7"),
            ("Color.Rgb { r = 2, g = 3, b = 5 }.score()", "6"),
            # `Self` names the impl's type in a pattern as in a construction.
            ("Color.Red.warmth()", "9"),
            ("Color.Rgb { r = 4, g = 0, b = 5 }.warmth()", "4"),
            ("Color.Green.warmth()", "0"),
            ("Point { x = 1, y = 2 }.flipped().x", "2"),
            ("at(Point { x = 0, y = 4 })", "4"),
            ("at(Point { x = 3, y = 1 })", "30"),
            ("at(Point { x = 3, y = 2 })", "-1"),
            ("match (true) { true => 1, false => 0 }", "1"),
            ("match (5) { 4 => 0, n => n * 2 }", "10"),
            ("{ let Point { x, y = b } = Point { x = 4, y = 5 }; x * 10 + b }", "45"),
            ("{ let { a, b = { c } } = { a = 1, b = { c = 2 } }; a * 10 + c }", "12"),
            (
                "match ({ a = 0, b = 7 }) { { a = 0, b } => b, { a, b = _ } => a }",
                "7",
            ),
            ("{ let _ = 3; let () = (); 8 }", "8"),
        )
        for main, expected in cases:
            with self.subTest(main=main):
                program = f"{enums}def main(): i32 = {main};\n"
                self.assertEqual(execute(compile_text(program)), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_modules(self) -> None:
        files = {
            "geo/points.snail": """\
                export { Point, Area }
                def Point := struct { x: i32, y: i32 };
                def Hidden := struct {};
                def Area := trait {
                    def area(self): i32;
                };
                impl Point {
                    def sum(self): i32 = self.x + self.y;
                }
                impl Point: Area {
                    def area(self): i32 = self.x * self.y;
                }
                """,
            "other.snail": """\
                export { Point, make, z }
                # Another Point, which must not collide with geo.points'.
                def Point := struct { z: i64 };
                def make(): Point = Point { z = 7 };
                def z(p: Point): i32 = i32(p.z);
                """,
            "main.snail": """\
                import {
                    geo.points { Point, Area }
                    other { make, z }
                }
                for[T: Area]
                def total(shape: T): i32 = shape.area();
                def main(): i32 = {
                    let p = Point { x = 2, y = 3 };
                    p.sum() * 1000 + total(p) * 10 + z(make())
                };
                """,
        }
        self.assertEqual(execute(compile_files(files)), "5067")
        failures = {
            "import { geo.points { Hidden } } def main(): unit = ();": "missing-symbol",
            "import { nowhere { Thing } } def main(): unit = ();": "missing-module",
            "import { geo.points { Point } } def Point := struct {};": "duplicate-name",
            "import { geo.points { Point } } def main(): unit = (); "
            "impl Point { def f(): unit = (); }": "orphan-impl",
            # A builtin type belongs to no module.
            "def main(): unit = (); impl string { def f(): unit = (); }": "orphan-impl",
            # An impl whose type names no type is wrong for that first.
            "def main(): unit = (); impl Unknown { def f(): unit = (); }": "missing-symbol",
            "def main(): unit = (); def Tr := trait {}; "
            "impl Tr { def f(): unit = (); }": "trait-as-type",
            # A trait's methods are in scope only where the trait is.
            "import { geo.points { Point } } "
            "def main(): unit = { let s = Point { x = 1, y = 2 }.area(); };": "missing-method",
        }
        for main, id_ in failures.items():
            with self.subTest(main=main), self.assertRaises(UserError) as raised:
                compile_files({**files, "main.snail": main})
            self.assertEqual(raised.exception.id, id_)
        # A generic method's parameter types mean what they do where they
        # are written: `Hidden` and `Self` are not the caller's.
        hints = {
            "lib.snail": """\
                export { Lib }
                def Hidden := struct { n: i64 };
                def Lib := struct { n: i64 };
                impl Lib {
                    def hidden(): Hidden = Hidden { n = 4 };
                    for[U: Type]
                    def sum(self, h: Hidden, other: Self, keep: U): i64 =
                        self.n + h.n + other.n;
                }
                """,
            "main.snail": """\
                import { lib { Lib } }
                def main(): i32 =
                    i32(Lib { n = 1 }.sum(Lib.hidden(), Lib { n = 2 }, true));
                """,
        }
        self.assertEqual(execute(compile_files(hints)), "7")
        # `common` and the names under it are the library's. A file beside the
        # entry is never read for one, and no module of the program has one;
        # any other name is free, the last part of a library module's too.
        thing = """\
            export { Thing }
            def Thing := struct {};
            impl Thing {
                def seven(): i32 = 7;
            }
            """
        main = """\
            import { %s { Thing } }
            def main(): i32 = Thing.seven();
            """
        self.assertEqual(
            execute(
                compile_files({"main.snail": main % "prelude", "prelude.snail": thing})
            ),
            "7",
        )
        with self.assertRaises(UserError) as raised:
            compile_files(
                {"main.snail": main % "common.mine", "common/mine.snail": thing}
            )
        self.assertEqual(raised.exception.id, "missing-module")
        with self.assertRaises(UserError) as raised:
            compile_files(
                {"common.snail": "def main(): unit = ();"}, path="common.snail"
            )
        self.assertEqual(raised.exception.id, "duplicate-name")
        # Nor does a declaration or a type parameter take a name a type has.
        for text in (
            "def i32 := struct { flag: bool };",
            "def Self := enum { A };",
            "def Arr := trait {};",
            "def S := struct {}; impl S { for[string: Type] def f(x: string): unit = (); }",
            "def P := struct {}; def S := struct {}; "
            "impl S { for[P: Type] def f(x: P): unit = (); }",
            "def B(T: Type) := struct { x: T }; "
            "for[T: Type] impl B(T) { for[T: Type] def f(self, y: T): unit = (); }",
        ):
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                compile_text(f"def main(): unit = (); {text}")
            self.assertEqual(raised.exception.id, "duplicate-name")
        # Taking one of the prelude's names is reported where it is declared.
        with self.assertRaises(UserError) as raised:
            compile_text("def main(): unit = ();\n\ndef Display := struct {};")
        self.assertEqual(raised.exception.id, "duplicate-name")
        self.assertEqual(raised.exception.loc.span.beg.line, 2)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_fmt(self) -> None:
        program = textwrap.dedent("""\
            def P := struct { x: i32, y: i32 };
            impl P: Display {
                def display(self): string = fmt("({}, {})", self.x, self.y);
            }
            extern def print(text: string) from "snail_runtime__print_utf8";
            def main(): unit = {
                let small: u8 = 255;
                let big: u64 = 18446744073709551615;
                let point = fmt("{}", P { x = 1, y = -2 });
                print(
                    fmt(
                        "n={} {} {} {} {} {} {}{{}}\\n",
                        -7, small, big, 1 << 4, true, 2.5, point,
                    )
                );
                print(fmt("{}{}{}", "é".concat(""), "".concat("ü"), point.concat("!\\n")));
                let tenth: f32 = 0.1;
                let large: f32 = 16777217.0;
                let third = f32(1.0 / 3.0);
                print(
                    fmt("{} {} {} {} {}\\n", tenth, large, third, -tenth / 0.0, f64(tenth))
                )
            };
            """)
        self.assertEqual(
            run(program),
            "n=-7 255 18446744073709551615 16 true 2.5 (1, -2){}\néü(1, -2)!\n"
            "0.1 16777216 0.33333334 -Infinity 0.10000000149011612\n",
        )
        cases = {
            # Braces, no values, one value alone, a trailing comma, a receiver.
            'print(fmt("{{}} and {{{}}}\\n", 1,))': "{} and {1}\n",
            'print(fmt("plain\\n"))': "plain\n",
            'print(fmt("{}", "alone\\n"))': "alone\n",
            'show(fmt("a{}", 12).utf8().len())': "3\n",
            # Values are evaluated once each, left to right.
            '{ let one = fmt("{}", 1); show(fmt("{}{}{}", one, fmt("<{}>", one), one)) }': "1<1>1\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        with self.assertRaises(UserError) as raised:
            plain = 'print(fmt("{}", Plain {}))'
            compile_text(main_program(plain, "def Plain := struct {};"))
        self.assertEqual(raised.exception.id, "unsatisfied-bound")
        for literal in ('"{x}"', '"{"', '"}"', '"{0}"', '"{} }"'):
            with self.subTest(literal=literal):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program(f"print(fmt({literal}, 1))"))
                self.assertEqual(raised.exception.id, "invalid-format")
        # `<<` shifts integers, and nothing else.
        shift = "def main(): i32 = 1 << 4;"
        self.assertEqual(execute(compile_text(shift)), "16")
        with self.assertRaises(UserError) as raised:
            compile_text(
                "def S := struct {};\ndef main(): unit = { let x = S {} << 1; () };"
            )
        self.assertEqual(raised.exception.id, "undefined-operator")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_integers_are_formatted_in_snail(self) -> None:
        values = {
            "i8": (-128, -1, 0, 127),
            "i16": (-32768, 32767),
            "i32": (-2147483648, -10, 9, 10, 99, 100, 2147483647),
            "i64": (-9223372036854775808, -1, 0, 9223372036854775807),
            "u8": (0, 255),
            "u16": (65535,),
            "u32": (4294967295,),
            "u64": (
                0,
                999999999,
                1000000000,
                9999999999999999999,
                10000000000000000000,
                18446744073709551615,
            ),
            "usize": (0, 4294967295),
        }
        cases = tuple((kind, v) for kind, each in values.items() for v in each)
        statements = "\n".join(
            f"let v{i}: {kind} = {value};\nshow(v{i});"
            for i, (kind, value) in enumerate(cases)
        )
        expected = "".join(f"{value}\n" for _, value in cases)
        program = main_program("{\n" + textwrap.indent(statements, "    ") + "\n}")
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # The digits are worked out by the library, in Snail: the module asks
        # its host for no number's text.
        wat = compile_text(program).wat
        self.assertIn('"snail_runtime__print_utf8"', wat)
        self.assertNotIn("snail_runtime__format", wat)
        # A program can name the library's modules, and its own definitions
        # can have the names of what is in them.
        direct = textwrap.dedent("""\
            import {
                common.digits { signed }
            }
            def valid := struct {};
            def main(): i32 = i32(signed(-1234).utf8().len());
            """)
        self.assertEqual(execute(compile_text(direct)), "5")
        shadowed = "def signed := struct {}; def valid := struct {};"
        self.assertEqual(run(main_program("show(-12)", shadowed)), "-12\n")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_floats_are_formatted_in_snail(self) -> None:
        program = textwrap.dedent("""\
            def main(): unit = {
                random64(0, 88172645463325252);
                random32(0, 1234567890123456789);
                thousandths(0);
                powers64(0);
                powers32(0);
                tiny(1);
                wide(1)
            };

            def next(state: u64): u64 =
                state * 6364136223846793005 + 1442695040888963407;

            def random64(i: i32, state: u64): unit =
                if (i != 1500) {
                    print(fmt("{}\\n", state.cast(f64)));
                    random64(i + 1, next(state))
                };

            def random32(i: i32, state: u64): unit =
                if (i != 1500) {
                    print(fmt("{}\\n", u32(state >> 32).cast(f32)));
                    random32(i + 1, next(state))
                };

            def thousandths(i: i32): unit =
                if (i != 1500) {
                    let wide = f64(i) / 1000.0;
                    let narrow = f32(i) / 1000.0;
                    print(fmt("{} {} {}\\n", wide, narrow, f64(i) / -7.0));
                    thousandths(i + 1)
                };

            def powers64(e: u64): unit =
                if (e < 2047) {
                    let bits = e << 52;
                    let above = (bits + 1).cast(f64);
                    let last = (bits + 4503599627370495).cast(f64);
                    print(fmt("{} {} {}\\n", bits.cast(f64), above, last));
                    powers64(e + 9)
                };

            def powers32(e: u32): unit =
                if (e != 255) {
                    let bits = e << 23;
                    let above = (bits + 1).cast(f32);
                    let last = (bits + 8388607).cast(f32);
                    print(fmt("{} {} {}\\n", bits.cast(f32), above, last));
                    powers32(e + 1)
                };

            def tiny(bits: u64): unit =
                if (bits != 200) {
                    let narrow = u32(bits).cast(f32);
                    print(fmt("{} {}\\n", bits.cast(f64), narrow));
                    tiny(bits + 1)
                };

            def wide(i: i32): unit =
                if (i != 1200) {
                    let large = f32(i) * 1e18;
                    let small = f32(i) * 1e-9;
                    print(
                        fmt("{} {} {} {}\\n", f64(i) * 1e18, f64(i) * 1e-9, large, small)
                    );
                    wide(i + 1)
                };

            extern def print(text: string) from "snail_runtime__print_utf8";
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
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch).split(), expected)
        # How JavaScript spells them, which the reference above agrees with.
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
            # An f32 at its own width; a tie goes to the even digit.
            "{ let f: f32 = 0.1; f }": "0.1",
            "{ let f: f32 = 16777217.0; f }": "16777216",
            "{ let f: f32 = 3.4028235e38; f }": "3.4028235e+38",
            "{ let f: f32 = 1e-45; f }": "1e-45",
            "{ let f: f32 = 0.000244140625; f }": "0.00024414062",
            "{ let f: f32 = 0.0; f / f }": "NaN",
        }
        body = "\n".join(("{", *(f"    show({case});" for case in cases), "}"))
        answers = "".join(f"{answer}\n" for answer in cases.values())
        self.assertEqual(run(main_program(body)), answers)
        self.assertEqual(spell_float(0.1 + 0.2, 53), "0.30000000000000004")
        self.assertEqual(spell_float(narrow(0.000244140625), 24), "0.00024414062")
        self.assertEqual(spell_float(1e21, 53), "1e+21")
        # No number's text comes from the host, and a program that prints no
        # float does not carry the powers of ten, of which `10^0` is `2^127`.
        wat = compile_text(main_program(body)).wat
        self.assertNotIn("snail_runtime__format", wat)
        self.assertIn("\\00" * 15 + "\\80", wat)
        without = compile_text(main_program("show(1)")).wat
        self.assertLess(len(without), len(wat) // 4)
        # The powers are what their module says they are: each power of ten
        # from `2^127` up to `2^128`, rounded up.
        files = "def main(): unit = ();"
        modules = PARSER.load(feedback.Module(Path("main.snail"), files))
        powers = next(m for m in modules if m.loc.module.path.stem == "powers")
        (table,) = (c.value for c in powers.constants)
        assert isinstance(table, ast.ArrayExpr)
        found: list[int] = []
        for pair in table.elements:
            assert isinstance(pair, ast.ArrayExpr)
            low, high = pair.elements
            assert isinstance(low, ast.IntExpr) and isinstance(high, ast.IntExpr)
            found.append(low.value + (high.value << 64))

        def ten(e: int) -> int:
            exact = Fraction(10) ** e
            log2 = exact.numerator.bit_length() - exact.denominator.bit_length()
            log2 -= Fraction(2) ** log2 > exact
            return math.ceil(exact * Fraction(2) ** (127 - log2))

        self.assertEqual(found, [ten(e) for e in range(-292, 325)])

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_host_answers_text(self) -> None:
        # An extern that answers a text is handed where to write its span. It
        # asks the program for a boxed array of bytes and fills it; the program
        # frees the array like any other.
        program = textwrap.dedent("""\
            extern def name(times: i32): string from "host_name";
            def main(): i32 = {
                let name = name(2);
                i32(fmt("{}!{}", name, name).utf8().len())
            };
            """)
        host = (
            "host_name(times, out) {"
            ' const bytes = new TextEncoder().encode("né".repeat(times));'
            " const box = instance.exports.snail_alloc_bytes(bytes.length);"
            " new Uint8Array(instance.exports.memory.buffer, box + 8, bytes.length).set(bytes);"
            " new Uint32Array(instance.exports.memory.buffer, out, 3).set([box, 0, bytes.length]);"
            " }"
        )
        self.assertEqual(execute(compile_text(program), host), "13")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_text_from_utf8(self) -> None:
        sequences = (
            # One scalar value each, at the ends of every length's range.
            (0,),
            (127,),
            (194, 128),
            (223, 191),
            (224, 160, 128),
            (237, 159, 191),
            (238, 128, 128),
            (239, 191, 191),
            (240, 144, 128, 128),
            (244, 143, 191, 191),
            (104, 195, 169, 226, 130, 172, 240, 159, 144, 140, 33),
            # A continuation byte with no lead, and a lead with too few.
            (128,),
            (191,),
            (195,),
            (226, 130),
            (240, 159, 144),
            (104, 105, 244),
            # More bytes than the value needs.
            (192, 128),
            (193, 191),
            (224, 159, 191),
            (240, 143, 191, 191),
            # A surrogate, a value past the last, and bytes that are no lead.
            (237, 160, 128),
            (237, 191, 191),
            (244, 144, 128, 128),
            (245, 128, 128, 128),
            (248, 136, 128, 128, 128),
            (255,),
            # A lead followed by something that does not continue it.
            (195, 40),
            (195, 195, 169),
            (226, 40, 172),
            (226, 130, 40),
            (226, 130, 192),
            (240, 40, 144, 140),
            (240, 159, 40, 140),
            (240, 159, 144, 40),
            (240, 159, 144, 255),
        )

        def utf8(sequence: tuple[int, ...]) -> bool:
            try:
                bytes(sequence).decode("utf-8")
            except UnicodeDecodeError:
                return False
            return True

        steps = "".join(
            f"    let b{i}: Arr(u8, {len(s)}) = [{', '.join(map(str, s))}];"
            f" show(valid(b{i}.span()));\n"
            for i, s in enumerate(sequences)
        )
        program = "import { common.utf8 { valid } }\n" + main_program(
            f"{{\n{steps}    show(valid(b0.span().subspan(1, 0)))\n}}"
        )
        expected = "".join(f"{str(utf8(s)).lower()}\n" for s in (*sequences, ()))
        self.assertIn("false", expected)
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(run(program, arch), expected)
        # Every pair of bytes: two of the 128 ASCII ones, or one of the 1,920
        # values that take two.
        pairs = textwrap.dedent("""\
            import { common.utf8 { valid } }
            def main(): i32 = count(0, 0);
            def count(pair: i32, valid_pairs: i32): i32 =
                if (pair == 65536) { valid_pairs } else {
                    let bytes = [u8(pair >> 8), u8(pair & 255)];
                    count(pair + 1, valid_pairs + (if (valid(bytes.span())) { 1 } else { 0 }))
                };
            """)
        self.assertEqual(execute(compile_text(pairs)), str(128 * 128 + 1920))
        # `string.try_from_utf8(bytes)` is the text over those bytes, which it
        # shares, or nothing when they are not UTF-8. `text.utf8()` is its
        # inverse.
        declarations = textwrap.dedent("""\
            def text(bytes: Span(u8)): string =
                match (string.try_from_utf8(bytes)) {
                    Option.Some { value } => value,
                    Option.None => "not UTF-8",
                };
            """)
        setup = "let b: Arr(u8, 6) = [104, 195, 169, 240, 159, 144];"
        cases = {
            "show(text(b.span().subspan(0, 3)))": "hé\n",
            "show(text(b.span()))": "not UTF-8\n",
            'show(text("snail 🐌".utf8()))': "snail 🐌\n",
            'show(text("héllo".utf8().subspan(1, 2)))': "é\n",
            'show(text("héllo".utf8().subspan(0, 2)))': "not UTF-8\n",
            'show(text("héllo".utf8().subspan(3, 0)).utf8().len())': "0\n",
            'show(string.try_from_utf8("a".utf8()) == Option.Some { value = "a" })': "true\n",
            "show(string.try_from_utf8(b.span()) == Option.None)": "true\n",
        }
        for (body, expected), arch in itertools.product(cases.items(), ARCHES):
            with self.subTest(body=body, arch=arch):
                program = main_program(f"{{ {setup} {body} }}", declarations)
                self.assertEqual(run(program, arch), expected)
        # Only the library writes `string(bytes)`, which checks nothing, and
        # only the prelude gives a builtin type methods.
        failures = {
            'show(string("a".utf8()))': "invalid-conversion",
            "show(string(5))": "invalid-conversion",
            "show(string.nothing())": "missing-method",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_bindings_stay_apart(self) -> None:
        # Expressions that start at one place bind locals of one name.
        cases = {
            "{ let add = |a: i32| |b: i32| a + b; show(add(1)(2)) }": "3\n",
            "{ let s = [[1, 2].span(), [3, 4].span()].span(); show(s[1][0]) }": "3\n",
            "{ let s = [1, 2, 3, 4].span(); show(s.subspan(1, 3).subspan(1, 2)[0]) }": "3\n",
            'print("a".concat("b").concat("c\\n"))': "abc\n",
            # A closure's own names are not ones a parameter can take.
            "{ let k = 2; let f = |env: i32, closure: i32| env + closure + k; show(f(1, 3)) }": "6\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        with self.assertRaises(UserError) as raised:
            compile_text(main_program("{ let f = |x: i32, x: i32| x; show(f(1, 2)) }"))
        self.assertEqual(raised.exception.id, "duplicate-name")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_arrays_that_are_not_stored_check_their_index(self) -> None:
        self.assertEqual(
            run(main_program('{ let xs = [(), ()]; let u = xs[1]; print("in\\n") }')),
            "in\n",
        )
        for body in (
            '{ let xs = [(), ()]; let u = xs[2]; print("out\\n") }',
            "{ let xs: Arr(i32, 0) = []; show(xs[0]) }",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body))

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_text_literals(self) -> None:
        # Longer than an instruction can list; equal literals share their data.
        long = "x" * 20000
        text = main_program(f'{{ print("{long}\\n"); print("{long}\\n") }}')
        self.assertEqual(run(text), (long + "\n") * 2)
        self.assertEqual(compile_text(text).wat.count("(data "), 1)
        escapes = r'print("\t|\\|\"|\u{e9}|\u{1F40C}|\0|\n")'
        self.assertEqual(run(main_program(escapes)), '\t|\\|"|é|🐌|\0|\n')
        for literal in (
            r'"\q"',
            r'"\x41"',
            r'"\u00e9"',
            r'"\u{D800}"',
            r'"\u{110000}"',
            r'"\N{BULLET}"',
        ):
            with self.subTest(literal=literal), self.assertRaises(UserError) as raised:
                compile_text(main_program(f"print({literal})"))
            self.assertEqual(raised.exception.id, "invalid-escape")
        with self.assertRaises(UserError) as raised:
            compile_text(r'def E := struct {}; impl E { extern def f() from "\x"; }')
        self.assertEqual(raised.exception.id, "invalid-escape")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_number_rules(self) -> None:
        cases = {
            # A sign written on a literal is part of the literal.
            "{ let x: i64 = -1; show(x) }": "-1\n",
            "{ let x: i8 = -128; show(x) }": "-128\n",
            "{ let x: i32 = -2147483648; show(x) }": "-2147483648\n",
            "{ let n: i64 = 5; show(n == -1); show(-1 + n) }": "false\n4\n",
            "{ let f: f32 = -0.5; show(f); show(f * +3.0) }": "-0.5\n-1.5\n",
            # A float saturates at a narrow integer's limits, as at a wide one's.
            "{ show(i8(300.0)); show(i8(-300.0)); show(u8(300.0)); show(u8(-1.0)) }": "127\n-128\n255\n0\n",
            "{ show(i16(1.0e9)); show(i32(3.0e10)); show(i8(0.0 / 0.0)) }": "32767\n2147483647\n0\n",
            # Integers wrap around, and a shift count is taken modulo the width.
            "{ let x: i32 = 2147483647; show(x + 1) }": "-2147483648\n",
            "{ let x: i8 = -128; show(x - 1); show(x % -1); show(x / 2) }": "127\n0\n-64\n",
            "{ let b: i8 = 1; show(b << 9); show(b << 7 >> 15) }": "2\n-1\n",
            "{ let u: u16 = 1; show(u << 17); show(1 << 33) }": "2\n2\n",
            # `&` and `^` bind tighter than a comparison.
            "{ let x: i32 = 6; show(x & 1 == 0); show(x ^ 3 == 5) }": "true\ntrue\n",
            # A conversion is a value, where a generic type with its
            # arguments is a type.
            "{ show(u64(7).display()); show(Span(u8).make(2, |i| u8(i)).len()) }": "7\n2\n",
            # A literal in a later branch or arm takes the first one's type.
            "{ let n: i64 = 5; let a = if (n > 9) { n } else { 0 }; show(a) }": "0\n",
            "{ let n: i64 = 5; let a = match (n > 9) { true => n, _ => 0 }; show(a) }": "0\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        # The least value divided by -1 traps at every width, as a zero divisor does.
        for body in (
            "{ let x: i8 = -128; show(x / -1) }",
            "{ let x: i16 = -32768; show(x / -1) }",
            "{ let x: i32 = -2147483648; show(x / -1) }",
            "{ let x: u8 = 1; show(x / 0) }",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body))
        failures = {
            "{ let x: u8 = -1; () }": "literal-out-of-range",
            "{ let x: i8 = 128; () }": "literal-out-of-range",
            "show(1e999)": "literal-out-of-range",
            "{ let f: f32 = 1e39; () }": "literal-out-of-range",
            "{ let f: f32 = 1e999; () }": "literal-out-of-range",
            "{ let x: u32 = 5; show(-x) }": "undefined-operator",
            # Nothing infers a literal's type through an expression.
            "{ let y: f32 = 1.0 / 3.0; () }": "type-mismatch",
            "{ let n: i64 = 1 + 2; () }": "type-mismatch",
            "{ let n: i64 = -(1); () }": "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_patterns_are_checked(self) -> None:
        declarations = textwrap.dedent("""\
            def E := enum { A { value: i32 }, B };
            def One := enum { Only { value: i32 } };
            def P := struct { x: bool, y: bool };
            """)
        cases = {
            # A case alone matches whatever its fields hold.
            "show(match (E.A { value = 3 }) { E.A => 1, E.B => 2 })": "1\n",
            # A text pattern compares with `eq`.
            'show(match ("b") { "a" => 1, "b" => 2, _ => 3 })': "2\n",
            # The derived `eq` of an enum of one case has no arm for another.
            "{ show(One.Only { value = 1 } == One.Only { value = 1 }); show(One.Only { value = 1 } == One.Only { value = 2 }) }": "true\nfalse\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body, declarations)), expected)
        failures = {
            # An arm the arms before it leave nothing for.
            "show(match (true) { _ => 1, true => 2 })": "unreachable-arm",
            "show(match (true) { true => 1, false => 2, _ => 3 })": "unreachable-arm",
            "show(match (5) { 1 => 1, 1 => 2, _ => 3 })": "unreachable-arm",
            'show(match ("a") { "a" => 1, "a" => 2, _ => 3 })': "unreachable-arm",
            "show(match (E.B) { E.A { value = _ } => 1, E.B => 2, E.A { value = 3 } => 3 })": "unreachable-arm",
            "show(match (P { x = true, y = true }) { P { x = true } => 1, P { x = false } => 2, P { y = true } => 3 })": "unreachable-arm",
            'show(match ("a") { "a" => 1 })': "non-exhaustive-match",
            # A case is built from exactly its fields, and tested by their names.
            "{ let e = E.A; () }": "field-mismatch",
            "{ let e = E.A { other = 1 }; () }": "field-mismatch",
            "{ let e = E.A { value = 1, value = 2 }; () }": "duplicate-name",
            "show(match (E.B) { E.A { other } => 1, _ => 2 })": "missing-field",
            "show(match (E.B) { E.A { value, value } => 1, _ => 2 })": "duplicate-name",
            "show(match (P { x = true, y = true }) { P { x = true, x = false } => 1, _ => 2 })": "duplicate-name",
            # A pattern names its type as an expression does: through the scope.
            "show(match (E.B) { F.B => 1, _ => 2 })": "missing-symbol",
            "show(match (E.B) { One.Only { value = _ } => 1, _ => 2 })": "pattern-mismatch",
            "show(match (P { x = true, y = true }) { E { x } => 1 })": "pattern-mismatch",
            # The value before `;` is dropped, so it must be Unit.
            "{ 1 + 2; show(3) }": "unused-value",
            '{ print("a") == (); show(3) }': "unused-value",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)
        # `let _ =` drops a value on purpose, and earlier arms may leave a rest.
        self.assertEqual(
            run(
                main_program(
                    "{ let _ = 1 + 2; show(match (E.A { value = 3 }) { E.A { value = 3 } => 1, E.A { value = _ } => 2, E.B => 3 }) }",
                    declarations,
                )
            ),
            "1\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_trait_names_its_method(self) -> None:
        declarations = textwrap.dedent("""\
            def A := trait {
                def name(self): string;
                for[T: Type]
                def twice(self, value: T): T = value;
            };
            def B := trait {
                def name(self): string;
            };
            def S := struct {};
            impl S: A {
                def name(self): string = "a";
            }
            impl S: B {
                def name(self): string = "b";
            }
            def G := struct {};
            impl G {
                for[T: A + B]
                def both(value: T): string = A.name(value).concat(B.name(value));
            }
            """)
        body = '{ show(fmt("{}{}{}", A.name(S {}), B.name(S {}), G.both(S {}))); show(A.twice(S {}, 7)); show(A.twice(S {}, 8)); show(B.name(&S {})) }'
        self.assertEqual(run(main_program(body, declarations)), "abab\n7\n8\nb\n")
        failures = {
            "show(S {}.name())": "ambiguous-method",
            "show(A.name())": "receiver-mismatch",
            "show(A.name(1))": "missing-method",
            "show(A.missing(S {}))": "missing-method",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_methods_are_checked_where_they_are_declared(self) -> None:
        # Nothing here is called by `main`, which only prints.
        failures = {
            'def Dead := struct {};\nimpl Dead {\n    def broken(): i32 = "text";\n}': "type-mismatch",
            "def Dead := struct {};\nimpl Dead {\n    for[T: Type]\n    def show(x: T): string = x.name();\n}": "missing-method",
            "def Dead := struct {};\nimpl Dead {\n    for[T: Type]\n    def one(): T = 1;\n}": "type-mismatch",
            "def Tr := trait {\n    def f(self): i32 = self.missing();\n};": "missing-method",
            "def Shape := trait {\n    def area(self): i32;\n};\ndef Sq := struct {};\nimpl Sq: Shape {\n    def area(self, extra: bool): i32 = 1;\n}": "signature-mismatch",
            "def Shape := trait {\n    def area(self): i32;\n};\ndef Sq := struct {};\nimpl Sq: Shape {\n    def area(self): i64 = 1;\n}": "signature-mismatch",
            # A method's type parameter needs the bounds the trait gives it.
            "def Tr := trait {\n    for[T: Type]\n    def f(self, x: T): T;\n};\ndef S := struct {};\nimpl S: Tr {\n    for[T: Eq]\n    def f(self, x: T): T = x;\n}": "signature-mismatch",
            # A const parameter stands only for a const parameter.
            "def Tr := trait {\n    for[n: usize]\n    def f(self, a: Arr(i32, n)): usize;\n};\ndef S := struct {};\nimpl S: Tr {\n    for[T: Type]\n    def f(self, a: Arr(i32, 3)): usize = 3;\n}": "signature-mismatch",
            'def Show := trait {\n    def show(self): string;\n};\nimpl i32: Show {\n    def show(self): string = "int";\n}\nfor[T: Type]\nimpl T: Show {\n    def show(self): string = "any";\n}': "overlapping-impls",
            "def P := struct {};\nimpl P {\n    def f(): i32 = 1;\n}\nimpl P {\n    def f(): i32 = 2;\n}": "duplicate-name",
            "def B(T: Type) := struct { x: T };\nfor[T: Type]\nimpl B(T) {\n    def f(self): i32 = 1;\n}\nimpl B(i32) {\n    def f(self): i32 = 2;\n}": "duplicate-name",
            # A struct has no `==` when one of its fields has none, whatever
            # its type parameters have.
            "def F := struct { f: Fn(i32) -> i32 };\nimpl F {\n    def same(self, other: F): bool = self == other;\n}": "undefined-operator",
            "def Sub := trait: PartialEq {};\ndef B(T: Type) := struct { x: T, g: Fn(i32) -> i32 };\nfor[T: PartialEq]\nimpl B(T): Sub {}": "unsatisfied-bound",
            # A struct's `==` asks its type parameters for theirs.
            "def Sub := trait: PartialEq {};\ndef B(T: Type) := struct { x: T };\nfor[T: Type]\nimpl B(T): Sub {}": "unsatisfied-bound",
        }
        for declarations, id_ in failures.items():
            with self.subTest(declarations=declarations):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program('print("x")', declarations))
                self.assertEqual(raised.exception.id, id_)
        # One check of a generic body holds for every type: bounds give their
        # traits' methods and their supertraits', and a trait's own method
        # sees what `Self` must implement.
        declarations = textwrap.dedent("""\
            def Named := trait {
                def name(self): string;
            };
            def Loud := trait: Named {
                def shout(self): string = fmt("{}!", self.name());
            };
            def Map := trait {
                for[U: Type]
                def map(self, f: Fn(i32) -> U): U;
            };
            def S := struct { n: i32 };
            impl S: Named {
                def name(self): string = "s";
            }
            impl S: Loud {}
            impl S: Map {
                for[V: Type]
                def map(self, f: Fn(i32) -> V): V = f(self.n);
            }
            def G := struct {};
            impl G {
                for[T: Loud]
                def twice(x: T): string = fmt("{}{}", x.shout(), x.name());
            }
            """)
        body = "{ show(G.twice(S { n = 2 })); show(S { n = 2 }.map(|x: i32| x + 1)) }"
        self.assertEqual(run(main_program(body, declarations)), "s!s\n3\n")
        # A method's own type parameter may have the name of its caller's.
        declarations = textwrap.dedent("""\
            def Pair(A: Type, B: Type) := struct { a: A, b: B };
            for[T: Type]
            impl Pair(T, T) {
                for[U: Type]
                def with(self, x: U): Pair(T, U) = Pair { a = self.a, b = x };
            }
            for[U: Type]
            def g(p: Pair(U, U), x: i32): Pair(U, i32) = p.with(x);
            """)
        body = "{ let q = g(Pair { a = true, b = false }, 3); show(q.a); show(q.b) }"
        self.assertEqual(run(main_program(body, declarations)), "true\n3\n")
        # A trait's method may take a const parameter of its own.
        declarations = textwrap.dedent("""\
            def Tr := trait {
                for[n: usize]
                def f(self, a: Arr(i32, n)): usize;
            };
            def S := struct {};
            impl S: Tr {
                for[m: usize]
                def f(self, a: Arr(i32, m)): usize = m;
            }
            """)
        body = "{ show(S {}.f([1, 2, 3])); show(Tr.f(S {}, [1])) }"
        self.assertEqual(run(main_program(body, declarations)), "3\n1\n")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_boxes(self) -> None:
        declarations = textwrap.dedent("""\
            def Point := struct { x: i32, y: i32 };
            impl Point {
                def total(self): i32 = self.x + self.y;
            }
            def List := enum { Nil, Cons { head: i32, tail: &List } };
            impl List {
                def sum(self, total: i32): i32 =
                    match (self) {
                        List.Nil => total,
                        List.Cons { head, tail } => tail.sum(total + head),
                    };
            }
            def Lists := struct {};
            impl Lists {
                def count(n: i32, rest: List): List =
                    if (n == 0) { rest } else {
                        Lists.count(n - 1, List.Cons { head = n, tail = &rest })
                    };
            }
            def Holder := struct { boxed: &Point, numbers: &Arr(i32, 3) };
            """)
        cases = {
            # `&e` puts a value in a box, and `.*` copies it out.
            "{ let p = &Point { x = 1, y = 2 }; show((p.*).x); show(p.*.y) }": "1\n2\n",
            "{ let b: &i64 = &5; show(b.*); show(&7) }": "5\n7\n",
            # What a box holds, read by several operands where the box is used
            # last.
            "{ let l = &List.Cons { head = 1, tail = &List.Nil }; show([l.*, l.*][1].sum(l.sum(0))) }": "2\n",
            # A field, a method and an index reach through a box, or two.
            "{ let p = &Point { x = 1, y = 2 }; show(p.x); show(p.total()) }": "1\n3\n",
            "{ let pp = &&Point { x = 5, y = 6 }; show(pp.y); show(pp.total()) }": "6\n11\n",
            "{ let a = &[10, 20, 30]; show(a[1]); show(a.len()) }": "20\n3\n",
            "{ let h = Holder { boxed = &Point { x = 1, y = 2 }, numbers = &[1, 2, 3] }; show(h.boxed.y + h.numbers[2]) }": "5\n",
            # A span of a boxed array shares the box; one of an array boxes it.
            "{ let a = &[10, 20, 30]; let s = a.span(); show(s[2]); show(s.subspan(1, 2)[0]) }": "30\n20\n",
            "{ let s = [10, 20, 30].span(); show(s[0] + s.subspan(2, 1)[0]) }": "40\n",
            # A type holds itself through a box, and a pattern sees through it.
            "show(List.Cons { head = 1, tail = &List.Cons { head = 2, tail = &List.Nil } }.sum(0))": "3\n",
            "{ let l = &List.Nil; show(match (l) { List.Nil => 1, List.Cons => 2 }) }": "1\n",
            "show(match (List.Cons { head = 1, tail = &List.Cons { head = 2, tail = &List.Nil } }) { List.Cons { tail = List.Cons { head } } => head, _ => 0 })": "2\n",
            # Boxes are equal when what they hold is.
            "{ show(&3 == &3); show(&List.Nil == &List.Cons { head = 1, tail = &List.Nil }) }": "true\nfalse\n",
            # A loop that passes and returns memory values keeps a constant stack.
            "show(Lists.count(100000, List.Nil).sum(0))": "705082704\n",
        }
        for (body, expected), arch in itertools.product(cases.items(), ARCHES):
            with self.subTest(body=body, arch=arch):
                self.assertEqual(run(main_program(body, declarations), arch), expected)
        failures = {
            "{ let p: Point = &Point { x = 1, y = 2 }; () }": "type-mismatch",
            "{ let p: &Point = Point { x = 1, y = 2 }; () }": "type-mismatch",
            "show(3.*)": "type-mismatch",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program(body, declarations))
                self.assertEqual(raised.exception.id, id_)
        # A type that holds itself without a box has no size, used or not.
        for text in (
            "def S := struct { s: S };",
            "def E := enum { A { next: E }, B };",
            "def A := struct { b: B }; def B := struct { a: Arr(A, 2) };",
            "def G(T: Type) := struct { value: T, more: G(T) };",
            # Nor does one that holds ever larger types of itself.
            "def Pair(T: Type) := struct { a: T, b: T }; def Bad(T: Type) := struct { x: Bad(Pair(T)) };",
            # An array holds its element type at any length, none included.
            "def S := struct { s: Arr(S, 0), x: i32 };",
            "def E := enum { A { e: Arr(E, 0) }, B };",
            "def G(n: usize) := struct { s: Arr(G(n), n) };",
        ):
            with self.subTest(text=text):
                with self.assertRaises(UserError) as raised:
                    compile_text(main_program('print("x")', text))
                self.assertEqual(raised.exception.id, "infinite-size")

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_main_may_answer_what_holds_a_block(self) -> None:
        # The host is not handed what `main` answers, so the entry releases it.
        declarations = textwrap.dedent("""\
            def Pt := struct { x: i32, y: i32 };
            def Opt := enum { Nothing, Some { b: &i32 } };
            extern def print(text: string) from "snail_runtime__print_utf8";
            """)
        answers = (
            'Opt = { print(fmt("{}\\n", 1)); Opt.Some { b = &1 } }',
            "Opt = Opt.Nothing",
            "&Pt = &Pt { x = 1, y = 2 }",
            'string = fmt("{}", 12)',
            'Pt = { print(fmt("{}\\n", 1)); Pt { x = 1, y = 2 } }',
        )
        for answer, arch in itertools.product(answers, ARCHES):
            with self.subTest(answer=answer, arch=arch):
                text = f"{declarations}def main(): {answer};\n"
                expected = "1\n" if "print(" in answer else ""
                self.assertEqual(run(text, arch), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_a_block_of_more_than_half_the_addresses_traps(self) -> None:
        # No size class holds it; only the host can ask for one.
        text = 'extern def huge() from "huge"; def main(): unit = huge();'
        halves: dict[Arch, str] = {"wasm32": "2 ** 31", "wasm64": "2n ** 63n"}
        for arch, half in halves.items():
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                config = config_in(Path(directory), {"main.snail": text}, arch)
                stages = compile_program(PARSER, config)
                host = f"huge() {{ instance.exports.snail_alloc_bytes({half}); }}"
                with self.assertRaises(subprocess.CalledProcessError) as raised:
                    execute(stages, host)
                self.assertIn("unreachable", cast(str, raised.exception.stderr))

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_blocks_are_counted_and_freed(self) -> None:
        # `run` fails a program that ends with a block not freed, or that
        # grows its memory past what a loop that frees would need.
        declarations = textwrap.dedent("""\
            def Named := struct { name: string, tags: Span(string) };
            def Tree := enum { Leaf, Node { left: &Tree, value: string, right: &Tree } };
            impl Tree {
                def size(self): i32 =
                    match (self) {
                        Tree.Leaf => 0,
                        Tree.Node { left, right } => left.size() + 1 + right.size(),
                    };
            }
            def Loops := struct {};
            impl Loops {
                def texts(n: i32, last: string): string =
                    if (n == 0) { last } else {
                        Loops.texts(n - 1, fmt("{}", "0123456789".concat(last).utf8().len()))
                    };
                def boxes(n: i32, held: &Named): usize =
                    if (n == 0) { held.tags.len() } else {
                        Loops.boxes(n - 1, &Named { name = held.name, tags = held.tags.subspan(0, 1) })
                    };
                def closures(n: i32, f: Fn(i32) -> i32): i32 =
                    if (n == 0) { f(0) } else {
                        let text = fmt("{}", n);
                        Loops.closures(n - 1, |x| f(x) + i32(text.utf8().len()))
                    };
                def pick(first: bool, a: &Tree, b: &Tree): &Tree = if (first) { a } else { b };
            }
            """)
        cases = {
            # Blocks shared by several owners, and owners of several kinds.
            '{ let tags = ["a", "b"].span(); let n = Named { name = "n", tags = tags }; let copies = [n, n, n]; show(copies[2].tags[1]) }': "b\n",
            '{ let leaf = &Tree.Leaf; let tree = Tree.Node { left = leaf, value = fmt("{}", 1), right = &Tree.Node { left = leaf, value = "v", right = leaf } }; show(tree.size()) }': "2\n",
            '{ let a = &Tree.Leaf; let b = &Tree.Node { left = a, value = fmt("{}", 2), right = a }; show(Loops.pick(false, a, b).size()); show(Loops.pick(true, a, b).size()) }': "1\n0\n",
            # A closure owns what it captures, and the call that runs it owns it.
            '{ let prefix = fmt("{}-", 7); let f = |n: i32| fmt("{}{}", prefix, n); let g = || f(1).concat(f(2)); show(g()) }': "7-17-2\n",
            # Loops: each turn frees what the turn before made.
            'show(Loops.texts(200000, "").utf8().len())': "2\n",
            'show(Loops.boxes(200000, &Named { name = fmt("{}", 1), tags = [fmt("{}", 2), "b"].span() }))': "1\n",
            "show(Loops.closures(2000, |x| x))": "6893\n",
        }
        for (body, expected), arch in itertools.product(cases.items(), ARCHES):
            with self.subTest(body=body, arch=arch):
                self.assertEqual(run(main_program(body, declarations), arch), expected)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_examples(self) -> None:
        examples = Path(__file__).parent.parent / "examples"
        outputs = {
            "arrays_records": "first 10, total 60\n",
            "fibonacci": "fibonacci(40) = 102334155\n",
            "generics": "42 hello\n",
            "hello_world": "Hello, world!\n",
            "traits": "origin-ish (2, 3)\n",
            "shapes": "total area 24\n",
        }
        assert NODE is not None
        with tempfile.TemporaryDirectory() as directory:
            for path, arch in itertools.product(
                sorted(examples.glob("*.snail")), ARCHES
            ):
                with self.subTest(path=path.name, arch=arch):
                    output = Path(directory) / arch / path.stem
                    config = Config(path, output, arch)
                    build(PARSER, config)
                    self.assertEqual(run_bundle(config.output), outputs[path.stem])

    def test_each_stage_is_written_as_it_is_made(self) -> None:
        hello = Path(__file__).parent.parent / "examples" / "hello_world.snail"
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(directory) / "build"
            config = Config(hello, output_directory, "wasm64")
            stages = compile_program(PARSER, config)
            self.assertEqual(stages.executable.pointer, "i64")
            written = {
                ".ast": ast.format_ast(stages.parsed),
                ".hir": hir.format_hir(stages.hir),
                ".mir": mir.format_mir(stages.mir),
                ".lir": lir.format_lir(stages.executable),
                ".wat": stages.wat,
            }
            for suffix, text in written.items():
                self.assertEqual(config.output.with_suffix(suffix).read_text(), text)
            # A program that is not well typed leaves its syntax, and nothing
            # of the build before it.
            broken = Path(directory) / "broken.snail"
            broken.write_text("def main(): unit = 1 + ();")
            with self.assertRaises(UserError):
                compile_program(PARSER, Config(broken, output_directory))
            written_after = [path.name for path in output_directory.iterdir()]
            self.assertEqual(written_after, ["broken.ast"])

    def test_serving_a_page_says_so_on_stderr(self) -> None:
        server = nullcontext(Mock(server_port=8000))
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(dist, "ThreadingHTTPServer", return_value=server),
            patch.object(dist.webbrowser, "open") as open_,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            dist.serve_page(Path("Main.html"))
        open_.assert_called_once_with("http://127.0.0.1:8000/Main.html")
        self.assertEqual(stdout.getvalue(), "")
        notice = "info[serving-page]: Serving http://127.0.0.1:8000/Main.html (Ctrl-C to stop)\n"
        self.assertEqual(stderr.getvalue(), notice)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_utf8_runtime_bundles_and_cli(self) -> None:
        text = textwrap.dedent("""\
            def main(): unit = {
                print_utf8("héllo 🌍\\n".utf8());
                print_utf8("done".utf8())
            };

            extern def print_utf8(text: Span(u8)) from "snail_runtime__print_utf8";
            """)
        assert NODE is not None
        with tempfile.TemporaryDirectory() as directory:
            config = config_in(Path(directory), {"main.snail": text})
            build(PARSER, config)
            page = dist.entry(config.output, "browser")
            self.assertIn('from "./snail_runtime_browser.mjs"', page.read_text())
            runtime = page.with_name("snail_runtime_browser.mjs")
            wasm = config.output.with_suffix(".wasm")
            harness = (
                'const {readFile} = await import("node:fs/promises");'
                "globalThis.fetch = async url => new Response(await readFile(url));"
                "globalThis.document = {getElementById: () => ({append: text => process.stdout.write(text)}), createTextNode: text => text};"
                f"const {{instantiate}} = await import({str(runtime)!r});"
                f"(await instantiate({str(wasm)!r})).exports.main();"
            )
            commands = {
                "nodejs": (NODE, str(dist.entry(config.output, "nodejs"))),
                "browser": (NODE, "--input-type=module", "-e", harness),
            }
            for target, command in commands.items():
                with self.subTest(target=target):
                    result = subprocess.run(
                        command, capture_output=True, text=True, check=True
                    )
                    self.assertEqual(result.stdout, "héllo 🌍\ndone")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hello.snail"
            path.write_text(text)
            result = subprocess.run(
                (
                    sys.executable,
                    "-m",
                    "snail",
                    "build",
                    str(path),
                ),
                cwd=directory,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            bundle = (Path(directory) / result.stdout.strip()).parent
            for name in ("hello.wasm", "main.mjs", "hello.html"):
                self.assertTrue((bundle / name).is_file(), name)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hello.snail"
            path.write_text(
                textwrap.dedent(
                    """
                    def main(): unit = print_utf8("hello".utf8());
                    extern def print_utf8(text: Span(u8)) from "snail_runtime__print_utf8";
                    """
                ).lstrip()
            )
            command = [sys.executable, "-m", "snail", "run", str(path)]
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "hello")
            path.write_text("def main(): unit = { let x = 1 / 0; };\n")
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("RuntimeError", result.stderr)


#
# Test helpers
#


def execute(stages: Stages, host: str = "") -> str:
    """Run a program's `main` and answer what it answers. `host` is more
    imports, as the methods of a JavaScript object; they may read `instance`."""
    assert WASM_OPT is not None and NODE is not None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        wat, binary = path / "input.wat", path / "input.wasm"
        wat.write_text(stages.wat)
        subprocess.run(
            (WASM_OPT, str(wat), "-o", str(binary), *dist.FEATURES),
            check=True,
            capture_output=True,
            text=True,
        )
        script = f'const fs = await import("node:fs/promises"); const {{instance}} = await WebAssembly.instantiate(await fs.readFile({str(binary)!r}), {{snail_runtime: {{snail_runtime__print_utf8() {{}}, {host}}}}}); console.log(instance.exports.main()); console.log(instance.exports.snail_live_blocks());'
        result = subprocess.run(
            (NODE, "--input-type=module", "-e", script),
            check=True,
            capture_output=True,
            text=True,
        )
        answer, live = result.stdout.strip().rsplit("\n", 1)
        assert live == "0", f"{live} blocks were never freed"
        return answer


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


def run(text: str, arch: Arch = "wasm32") -> str:
    """Build a program for Node with its runtime, run it, and answer its output."""
    with tempfile.TemporaryDirectory() as directory:
        config = config_in(Path(directory), {"main.snail": text}, arch)
        build(PARSER, config)
        return run_bundle(config.output)


def run_bundle(output: Path) -> str:
    """Run the program a bundle holds under Node and answer its output. A
    program that ends with a block allocated and not freed fails."""
    assert NODE is not None
    script = output.with_name("checked.mjs")
    script.write_text(
        textwrap.dedent(f"""\
        import {{ readFile }} from "node:fs/promises";
        import {{ instantiate }} from "./snail_runtime_common.mjs";

        const bytes = await readFile(new URL("./{output.name}.wasm", import.meta.url));
        const instance = await instantiate(bytes, (text) => process.stdout.write(text));
        instance.exports.main();
        const live = instance.exports.snail_live_blocks();
        if (live !== 0) {{
            console.error(`${{live}} blocks were never freed`);
            process.exit(3);
        }}
        // A loop that frees what it allocates stays small.
        const megabytes = instance.exports.memory.buffer.byteLength >> 20;
        if (megabytes > 64) {{
            console.error(`the memory grew to ${{megabytes}} MB`);
            process.exit(4);
        }}
        """)
    )
    command = (NODE, str(script))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise subprocess.CalledProcessError(
            result.returncode, command, result.stdout, result.stderr
        )
    return result.stdout


def main_program(body: str, declarations: str = "") -> str:
    """A program whose `main` is the body; `show(x)` prints x and a newline."""
    return "\n".join(
        (
            declarations,
            'extern def print(text: string) from "snail_runtime__print_utf8";',
            "for[T: Display]",
            'def show(value: T): unit = print(fmt("{}\\n", value));',
            "def main(): unit =",
            textwrap.indent(body, "    ") + ";",
        )
    )


def compile_text(text: str) -> Stages:
    return compile_files({"main.snail": text})


def compile_files(files: Mapping[str, str], path: str = "main.snail") -> Stages:
    """What each stage made of a program, written to a directory that is gone
    afterwards."""
    with tempfile.TemporaryDirectory() as directory:
        return compile_program(PARSER, config_in(Path(directory), files, path=path))


def config_in(
    directory: Path,
    files: Mapping[str, str],
    arch: Arch = "wasm32",
    path: str = "main.snail",
) -> Config:
    """Write the files to the directory, and answer how to build the program
    they make, from the one at `path`, into its `build` directory."""
    for name, text in files.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(textwrap.dedent(text))
    return Config(directory / path, directory / "build", arch)


PARSER = Parser()


if __name__ == "__main__":
    unittest.main()
