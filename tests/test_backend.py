import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from volute import ast, dist, llvm, mir, parser, perceus, source, tir, vocab
from volute.excepts import InternalError, UserError

__all__ = ["BackendTests"]


CLANG = shutil.which("clang")
HAS_TOOLS = CLANG is not None and (
    Path(dist.resolve_ninja()).is_file()
    or shutil.which(dist.resolve_ninja()) is not None
)

#
# Compiler and integration tests
#


class BackendTests(unittest.TestCase):
    def test_static_calls_and_extern_signatures(self) -> None:
        file = parse(
            'struct Print extern def print_utf8(text: Text) from "print" struct Main def main() = Print::print_utf8("hello")'
        )
        print_struct, print_impl, main_struct, main_impl = file.definitions
        assert isinstance(print_struct, ast.Struct)
        assert isinstance(print_impl, ast.Impl)
        assert isinstance(main_struct, ast.Struct)
        assert isinstance(main_impl, ast.Impl)
        self.assertEqual(print_impl.defs[0].link_name, "print")
        self.assertIsNone(print_impl.defs[0].body)
        self.assertIsInstance(main_impl.defs[0].body, ast.StaticMethodCallExpr)
        src = llvm.emit(
            perceus.apply(
                mir.lower(
                    tir.elaborate(
                        parser.Parser().program_from_file("main", file), "Main"
                    )
                )
            )
        ).ir
        self.assertIn('declare void @"print"(ptr', src)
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
        src = llvm.emit(
            compile_text(main_program('Console { tag = 1 }.line("x")', declarations))
        ).ir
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
        src = llvm.emit(
            compile_text(
                textwrap.dedent("""\
                struct Main
                  def main() -> Int32 = Identity::id(1) + Identity::id(2)
                  def unused() -> Text = Identity::id("never lowered")
                struct Identity
                  def id<T>(value: T) -> T = value
                """)
            )
        ).ir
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
                "struct Main def main() = let x: UInt8 = 256 in ()",
                "literal-out-of-range",
            ),
            (
                "struct Main def main() = let x = [1] in let y = x[Int32(0)] in ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = []",
                "missing-annotation",
            ),
            (
                "struct Main def main() = let x = if true then 1 else false in ()",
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
                "struct Main def main() = let a: Span<Int32> = [1, 2] in ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = let b = [1] == [1] in ()",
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
                "struct S struct Main def main() = let b = S {} == S {} in ()",
                "unsatisfied-bound",
            ),
            (
                "struct Main def same<T>(a: T, b: T) -> Bool = a == b "
                "def main() = let b = Main::same(1, 1) in ()",
                "unsatisfied-bound",
            ),
            (
                "derive(Eq) struct S struct Main def main() = let b = S {} == S {} in ()",
                "unsatisfied-bound",
            ),
            ("trait E: Missing", "missing-symbol"),
            (
                "trait P = def p(self) -> Int32 trait E: P struct S impl S: E "
                "struct Main def g<T: E>(x: T) = () def main() = Main::g(S {})",
                "unsatisfied-bound",
            ),
            (
                "trait A = def a(self) -> Int32 trait B = def b(self) -> Int32 for<T: B> impl T: A = def a(self) -> Int32 = self.b() for<T: A> impl T: B = def b(self) -> Int32 = self.a() struct Main def main() = let x = 1.a() in ()",
                "bound-cycle",
            ),
            (
                "struct Main def main() = let a: [2]Int32 = [1, 2, 3] in ()",
                "type-mismatch",
            ),
            (
                "trait Tr struct S for<T> impl S: Tr",
                "unconstrained-type-parameter",
            ),
            ("struct S<T: Int32> { x: T }", "not-a-trait"),
            (
                "trait I = def f(self) -> Int32 struct S impl S: I = def f(self) = () "
                "struct Main def main() = let x = S {}.f() in ()",
                "signature-mismatch",
            ),
            (
                "trait I = def f(self) -> Int32 struct S "
                "impl S: I = def f(self) -> Int32 = 1 for<T> impl T: I = def f(self) -> Int32 = 2 "
                "struct Main def main() = let x = S {}.f() in ()",
                "overlapping-impls",
            ),
            (
                # Overlapping blanket impls are rejected at declaration time.
                "trait A trait B trait I = def f(self) -> Int32 struct S "
                "impl S: A impl S: B "
                "for<T: A> impl T: I = def f(self) -> Int32 = 1 for<T: B> impl T: I = def f(self) -> Int32 = 2 "
                "struct Main def main() = let x = S {}.f() in ()",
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
                # Array whose byte size overflows 64-bit size limit is rejected.
                "struct Main def main() = let a: Option<[1152921504606846976]Int64> = Option::None in ()",
                "array-too-long",
            ),
            (
                "trait I = def f(self) -> Int32 struct S struct Main "
                "def g<T: I>(x: T) = () def main() = Main::g(S {})",
                "unsatisfied-bound",
            ),
            (
                "trait I = def f(self) -> Int32 struct S struct B<T: I> { x: T } "
                "struct Main def main() = let b = B { x = S {} } in ()",
                "unsatisfied-bound",
            ),
            (
                "trait I = def f(self) -> Int32 struct S "
                "struct Main def main() = let i: I = S {} in ()",
                "trait-as-type",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def f(c: C) -> Int32 = match c with | C::A -> 1 "
                "def main() = let x = Main::f(C::A) in ()",
                "non-exhaustive-match",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def f(c: C) -> Int32 = match c with | C::A -> 1 | C::B { value = 0 } -> 2 "
                "def main() = let x = Main::f(C::A) in ()",
                "non-exhaustive-match",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = let x = C::D in ()",
                "missing-case",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = let x = C::B in ()",
                "field-mismatch",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = let x = C::A == C::A in ()",
                "unsatisfied-bound",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = match 1 with | C::A -> () | _ -> ()",
                "pattern-mismatch",
            ),
            (
                "enum L<T> | E | N { value: T } struct Main def main() = let x = L::E in ()",
                "cannot-infer",
            ),
            (
                "enum C | A | B { value: Int32 } struct Main def main() = let C::A = C::A in ()",
                "refutable-pattern",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = let P { a = 1 } = P { a = 2 } in ()",
                "refutable-pattern",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = let P { a } = 1 in ()",
                "pattern-mismatch",
            ),
            (
                "struct P { a: Int32 } struct Main def main() = let P { z } = P { a = 1 } in ()",
                "missing-field",
            ),
            # A type parameter is opaque: it has its bounds' methods alone.
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T: I>(v: T) -> Int32 = v.x def main() = let y = Main::g(S { x = 1 }) in ()",
                "missing-field",
            ),
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T: I>(v: T) -> Int32 = v def main() = let y = Main::g(S { x = 1 }) in ()",
                "type-mismatch",
            ),
            (
                "trait I = def f(self) -> Int32 struct S { x: Int32 } impl S: I = def f(self) -> Int32 = self.x struct Main "
                "def g<T>(v: T) -> Int32 = v.f() def main() = let y = Main::g(S { x = 1 }) in ()",
                "missing-method",
            ),
            (
                "struct Box<T> { value: T } def make<U>() -> Int32 = 1 "
                "struct Main def main() = let b = Box<Int32>::make() in ()",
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
                "struct Main def main() = let P { x, x } = P { x = 1, y = 2 } in ()",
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
            "enum Box<T> | Empty | Full { value: T } "
            "struct Pair<T> { left: T, right: Box<T> } "
            "struct Main def main() = let p = Pair { left = 1, right = Box::Empty } in ()"
        )

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_numeric_control_flow_and_recursion(self) -> None:
        cases = (
            (
                "struct Main def main() -> Int32 = 2 + 3 * 4",
                "14",
            ),
            (
                "struct Main def main() -> Int32 = let x = 1 in (let x = 2 in x) + x",
                "3",
            ),
            (
                "struct Main def main() -> Int32 = let x = 1 in (if false then (let x = 2 in x) else x) + x",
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
                "struct Main def main() -> Int32 = let x = if true then 4 else 5 in x * 2",
                "8",
            ),
            (
                "struct Main def main() -> Int32 = Int32(UInt8(300))",
                "44",
            ),
            (
                "struct Main def main() -> Int32 = let x: USize = 3 in Int32(x * 2 - 1)",
                "5",
            ),
            (
                "struct Main def main() -> Int32 = let b: UInt8 = 200 in Int32(b + 100)",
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
              def payload(m: Maybe<Unit>) -> Int32 =
                match m with
                  | Maybe::Some { value = () } -> 7
                  | Maybe::None -> 0
              def main() -> Int32 =
                let u = () in
                let w = Wrapped { marker = Marker {}, nothing = Main::id(u) } in
                let m = Mixed { d = 4, c = w.marker, b = 3, a = w.nothing } in
                let units: [3]Unit = [(), (), ()] in
                let none: [0]Int32 = [] in
                m.sum() * 1000 + Int32(units.len()) * 100 + Main::payload(Maybe::Some { value = () }) * 10 + Int32(none.len())
            """)
        compiled = compile_text(program)
        self.assertEqual(execute(compiled), "7370")
        src = llvm.emit(compiled).ir
        self.assertNotIn("main_Wrapped", src)
        self.assertNotIn("main_Marker", src)
        self.assertIn("main_Mixed", src)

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
            struct Pair<A, B>
            { left: A
            , right: B }

            struct Main
              def same<T: PartialEq>(a: T, b: T) -> Bool = a == b
              def bit(b: Bool, place: Int32) -> Int32 = if b then place else 0
              def main() -> Int32 =
                let p = Point { x = 1, y = 2 } in
                Main::bit(p == Point { y = 2, x = 1 }, 1)
                  + Main::bit(p != Point { x = 1, y = 3 }, 2)
                  + Main::bit(Shape::Circle { center = p, radius = 1.5 } == Shape::Circle { radius = 1.5, center = p }, 4)
                  + Main::bit(Shape::Circle { center = p, radius = 1.5 } == Shape::Square { corner = p, side = 1 }, 8)
                  + Main::bit("héllo" == "héllo", 64)
                  + Main::bit("a" != "b", 128)
                  + Main::bit(Main::same(Pair { left = p, right = "x" }, Pair { left = p, right = "x" }), 512)
                  + Main::bit(() == (), 1024)
                  + Main::bit(Shape::Empty == Shape::Empty, 2048)
            """)
        # Each comparison that holds sets its bit; the 8 one must not.
        self.assertEqual(execute(compile_text(program)), "3783")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_records_arrays_and_specializations(self) -> None:
        cases = (
            (
                "struct Main def main() -> Int32 = [4, 8][1]",
                "8",
            ),
            (
                "struct Main def main() -> Int32 = Int32([4, 8].len())",
                "2",
            ),
            (
                "struct Main def main() -> Int32 = let a: [0]Int32 = [] in Int32(a.len())",
                "0",
            ),
            (
                'struct Main def main() -> Int32 = Int32("héllo".len())',
                "6",
            ),
            (
                "struct Box<T> { value: T } def get(self) -> T = self.value def copy(self, value: T) -> Box<T> = Box<T> {value=value} struct Main def main() -> Int32 = Box {value=1}.copy(2).get()",
                "2",
            ),
            (
                "struct Identity def id<T>(x: T) -> T = x struct Main def main() -> Int32 = let first = Identity::id(4) in if Identity::id(true) then first else 0",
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
            struct Point { x: Int32, y: Int32 }
            struct Main
              def at(p: Point) -> Int32 =
                match p with
                  | Point { x = 0, y } -> y
                  | Point { x, y = 1 } -> x * 10
                  | _ -> -1
            """)
        cases = (
            ("Color::Red.score()", "1"),
            ("Color::Green.score()", "10"),
            ("Color::Rgb { r = 2, g = 0, b = 5 }.score()", "7"),
            ("Color::Rgb { r = 2, g = 3, b = 5 }.score()", "6"),
            ("Main::at(Point { x = 0, y = 4 })", "4"),
            ("Main::at(Point { x = 3, y = 1 })", "30"),
            ("Main::at(Point { x = 3, y = 2 })", "-1"),
            ("match true with | true -> 1 | false -> 0", "1"),
            ("match 5 with | 4 -> 0 | n -> n * 2", "10"),
            ("let Point { x, y = b } = Point { x = 4, y = 5 } in x * 10 + b", "45"),
            ("let _ = 3 in let () = () in 8", "8"),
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
                    let p = Point { x = 2, y = 3 } in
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
                            import { prelude.core { Panic } }
                            struct Main
                              def main() -> Int32 =
                                if false then Panic::trap() else 1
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
            "def main() = let s = Point { x = 1, y = 2 }.area() in ()": "missing-method",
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
    def test_constant_array_lowering(self) -> None:
        declarations = textwrap.dedent("""\
            struct Pair { a: UInt16, b: Int64 }
            enum Tag
              | One { n: Int32 }
              | Two { x: Int32, y: Int32 }
            """)
        body = textwrap.dedent("""\
            let i: USize = 1 in
            let p = [Pair { a = 7, b = -10 }, Pair { a = 42, b = 999999999999 }][i] in
            let t = [Tag::One { n = 3 }, Tag::Two { x = 4, y = 5 }][i] in
            let sum = match t with
              | Tag::One { n } -> n
              | Tag::Two { x, y } -> x + y in
            let zeros: [16]UInt8 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] in
            show(fmt("{} {} {} {}", p.a, p.b, sum, zeros[3] + zeros[0]))
            """)
        self.assertEqual(run(main_program(body, declarations)), "42 999999999999 9 0\n")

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
                let small: UInt8 = 255 in
                let big: UInt64 = 18446744073709551615 in
                let point = fmt("{}", P { x = 1, y = -2 }) in
                Print::print(
                  fmt(
                    "n={} {} {} {} {} {} {}{{}}\\n",
                    -7, small, big, 1 << 4, true, 2.5, point,
                  )
                );
                Print::print(fmt("{}{}{}", "é".concat(""), "".concat("ü"), point.concat("!\\n")));
                let tenth: Float32 = 0.1 in
                let large: Float32 = 16777217.0 in
                let third = Float32(1.0 / 3.0) in
                Print::print(
                  fmt("{} {} {} {} {}\\n", tenth, large, third, -tenth / 0.0, Float64(tenth))
                )
            """)
        self.assertEqual(
            run(program),
            "n=-7 255 18446744073709551615 16 true 2.5 (1, -2){}\néü(1, -2)!\n"
            "0.1 1.677722e+07 0.3333333 -Infinity 0.100000001490116\n",
        )
        cases = {
            # Braces, no values, one value alone, a trailing comma, a receiver.
            'Print::print(fmt("{{}} and {{{}}}\\n", 1,))': "{} and {1}\n",
            'Print::print(fmt("plain\\n"))': "plain\n",
            'Print::print(fmt("{}", "alone\\n"))': "alone\n",
            'show(fmt("a{}", 12).len())': "3\n",
            # Values are evaluated once each, left to right.
            'let one = fmt("{}", 1) in show(fmt("{}{}{}", one, fmt("<{}>", one), one))': "1<1>1\n",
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
            compile_text("struct S struct Main def main() = let x = S {} << 1 in ()")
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
            'Print::print("a".concat("b").concat("c\\n"))': "abc\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_arrays_that_are_not_stored_check_their_index(self) -> None:
        self.assertEqual(
            run(
                main_program(
                    'let xs = [(), ()] in let u = xs[1] in Print::print("in\\n")'
                )
            ),
            "in\n",
        )
        for body in (
            'let xs = [(), ()] in let u = xs[2] in Print::print("out\\n")',
            "let xs: [0]Int32 = [] in show(xs[0])",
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
        self.assertEqual(llvm.emit(compile_text(text)).ir.count("x" * 20000), 1)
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
            "let x: Int64 = -1 in show(x)": "-1\n",
            "let x: Int8 = -128 in show(x)": "-128\n",
            "let x: Int32 = -2147483648 in show(x)": "-2147483648\n",
            'let a: Int64 = -9223372036854775808 in let b: Int64 = 0 in let c: UInt64 = 18446744073709551615 in show(fmt("{} {} {}", a, b, c))': "-9223372036854775808 0 18446744073709551615\n",
            "let n: Int64 = 5 in show(n == -1); show(-1 + n)": "false\n4\n",
            "let f: Float32 = -0.5 in show(f); show(f * 3.0)": "-0.5\n-1.5\n",
            # A float saturates at a narrow integer's limits, as at a wide one's.
            "show(Int8(300.0)); show(Int8(-300.0)); show(UInt8(300.0)); show(UInt8(-1.0))": "127\n-128\n255\n0\n",
            "show(Int16(1.0e9)); show(Int32(3.0e10)); show(Int8(0.0 / 0.0))": "32767\n2147483647\n0\n",
            # Integers wrap around, and a shift count is taken modulo the width.
            "let x: Int32 = 2147483647 in show(x + 1)": "-2147483648\n",
            "let x: Int8 = -128 in show(x - 1); show(x % -1); show(x / 2)": "127\n0\n-64\n",
            "let b: Int8 = 1 in show(b << 9); show(b << 7 >> 15)": "2\n-1\n",
            "let u: UInt16 = 1 in show(u << 17); show(1 << 33)": "2\n2\n",
            # `&`, `^`, and `|` all bind tighter than a comparison.
            "let x: Int32 = 6 in show(x & 1 == 0); show(x ^ 3 == 5); show(1 | 2 == 3)": "true\ntrue\ntrue\n",
            # Expected type propagates into value-preserving unary/binary expressions.
            'let y: Float32 = 1.0 / 2.0 in let z: Float32 = -(1.0 + 2.0) / 2.0 in let n: Int64 = 1 + 2 in let m: Int64 = -(1) in let u: UInt8 = ~0 in show(fmt("{} {} {} {} {}", y, z, n, m, u))': "0.5 -1.5 3 -1 255\n",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(run(main_program(body)), expected)
        # The least value divided by -1 traps at every width, as a zero divisor does.
        for body in (
            "let x: Int8 = -128 in show(x / -1)",
            "let x: Int16 = -32768 in show(x / -1)",
            "let x: Int32 = -2147483648 in show(x / -1)",
            "let x: UInt8 = 1 in show(x / 0)",
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(body))
        failures = {
            "let x: UInt8 = -1 in ()": "literal-out-of-range",
            "let x: Int8 = 128 in ()": "literal-out-of-range",
            "show(1e999)": "literal-out-of-range",
            "let f: Float32 = 1e39 in ()": "literal-out-of-range",
            "let x: UInt32 = 5 in show(-x)": "unsatisfied-bound",
            # Explicit mismatched operand types still fail against the expected type.
            "let x: Int32 = Int64(1) + 2 in ()": "type-mismatch",
            "let x: UInt8 = 1 + Int32(2) in ()": "type-mismatch",
            "let y: Float32 = Float64(1.0) / 3.0 in ()": "type-mismatch",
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
            "let e = E::A in ()": "field-mismatch",
            "let e = E::A { other = 1 } in ()": "field-mismatch",
            "let e = E::A { value = 1, value = 2 } in ()": "duplicate-name",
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
        # `let _ =` drops a value on purpose, and earlier arms may leave a rest.
        self.assertEqual(
            run(
                main_program(
                    "let _ = 1 + 2 in show(match E::A { value = 3 } with | E::A { value = 3 } -> 1 | E::A { value = _ } -> 2 | E::B -> 3)",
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
            "arrays_records": "first 10, total 60\n",
            "fibonacci": "969323029\n",
            "generics": "42 hello\n",
            "hello_world": "Hello, world!\n",
            "traits": "origin-ish (2, 3)\n",
            "shapes": "total area 24\n",
        }
        assert CLANG is not None
        with tempfile.TemporaryDirectory() as directory:
            for path in sorted(examples.glob("*.volute")):
                with self.subTest(path=path.name):
                    expected = entries[path.stem]
                    parsed = parser.Parser().parse_program(path, examples)
                    program = perceus.apply(mir.lower(tir.elaborate(parsed, "Main")))
                    output = Path(directory) / path.stem
                    entry_bin = dist.build(program, output)
                    result = subprocess.run(
                        (str(entry_bin),),
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertEqual(result.stdout, expected)
                    self.assertEqual(result.stderr, "")

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_utf8_runtime_bundles_and_cli(self) -> None:
        text = 'struct Main def main() = Print::print_utf8("héllo 🌍\\n"); Print::print_utf8("done") struct Print extern def print_utf8(text: Text) from "volute_runtime__print_utf8"'
        program = compile_text(text)
        with tempfile.TemporaryDirectory() as directory:
            entry_bin = dist.build(program, Path(directory) / "native")
            result = subprocess.run(
                (str(entry_bin),), capture_output=True, text=True, check=True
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
                ),
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli_native.returncode, 0, cli_native.stderr)
            native_bin = Path(cli_native.stdout.strip())
            self.assertTrue(native_bin.is_file())
            self.assertTrue(native_bin.with_name("Main.ll").is_file())
            self.assertTrue(native_bin.with_name("Main_ffi.c").is_file())
            self.assertTrue(native_bin.with_name("Main.h").is_file())

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hello.volute"
            path.write_text(
                'struct Main def main() = Print::print_utf8("hello") struct Print extern def print_utf8(text: Text) from "volute_runtime__print_utf8"'
            )
            command = [sys.executable, "-m", "volute.cli", "run", str(path)]
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "hello")
            path.write_text("struct Main def main() = let x = 1 / 0 in ()")
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_noa(self) -> None:
        # `noa` functions can call `noa` methods and inspect text without allocating.
        declarations = textwrap.dedent("""\
            trait Metric =
              def weight(self) noa -> Int32
            trait Open =
              def score(self) -> Int32
            struct Pt { x: Int32, y: Int32 }
              def add(self, n: Int32) noa -> Int32 = self.x + self.y + n
              def scan(t: Text) noa -> Int32 =
                let same = if t == "hi" then 1 else 0 in
                Int32(t.len()) + Int32(t.byte(0)) + same
            impl Pt: Metric =
              def weight(self) noa -> Int32 = self.x + self.y
            impl Pt: Open =
              # A `noa` impl satisfies a non-`noa` trait method.
              def score(self) noa -> Int32 = self.x * self.y
            struct Alloc
              def format_num(n: Int32) -> Text = fmt("{}", n)
            """)
        body = (
            "let p = Pt { x = 3, y = 4 } in "
            'show(p.add(1) + Pt::scan("hi") + p.weight() + p.score())'
        )
        # 8 + (2 + 104 + 1) + 7 + 12 = 134
        self.assertEqual(run(main_program(body, declarations)), "134\n")
        # `noa` rejects allocating calls, `fmt`, and non-`noa` impls of `noa` trait methods.
        failures = {
            "struct Bad def f() noa -> Text = Alloc::format_num(1)": "noa-violation",
            'struct Bad def f() noa -> Text = fmt("x={}", 1)': "noa-violation",
            "struct Bad def f(self) -> Int32 = 1 impl Bad: Metric = def weight(self) -> Int32 = 1": "signature-mismatch",
        }
        for bad, id_ in failures.items():
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                compile_text(main_program("()", declarations + "\n" + bad))
            self.assertEqual(raised.exception.id, id_)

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
            "let a = Vec2 { x = 6, y = 10 } in let b = Vec2 { x = 2, y = 3 } in show(a + b); show(a - b); show(a * b); show(a / b); show(a % b); show(-b)": "(8, 13)\n(4, 7)\n(12, 30)\n(3, 3)\n(0, 1)\n(-2, -3)\n",
            "let a = Bits { raw = 6 } in let b = Bits { raw = 3 } in let s = Bits { raw = 1 } in show((a | b).raw); show((a & b).raw); show((a ^ b).raw); show((a << s).raw); show((a >> s).raw); show((~Bits { raw = 0 }).raw)": "7\n2\n5\n12\n3\n4294967295\n",
            "let f = Flag { on = true } in show((!f).on)": "false\n",
            "let a = Score { value = 3 } in let b = Score { value = 5 } in show(a < b); show(a <= a); show(b > a); show(a >= b)": "true\ntrue\ntrue\nfalse\n",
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
            "let f = Flag { on = true } in let _ = f + f in ()": "unsatisfied-bound",
            "let f = Flag { on = true } in let _ = -f in ()": "unsatisfied-bound",
            "let a = Vec2 { x = 1, y = 2 } in let _ = a + 1 in ()": "type-mismatch",
            "let a = Vec2 { x = 1, y = 2 } in let _ = a < a in ()": "unsatisfied-bound",
        }
        for body, id_ in failures.items():
            with self.subTest(body=body), self.assertRaises(UserError) as raised:
                compile_text(main_program(body, declarations))
            self.assertEqual(raised.exception.id, id_)

    def test_mir_verifier(self) -> None:
        span_layout = mir.Layout(24, 8, None, rc=mir.RcSpan(0, 0))
        bool_layout = mir.Layout(1, 1, "i32", prim="Bool")
        owned_slot = mir.LocalDecl(0, "s", "slot", span_layout)
        flag = mir.LocalDecl(1, "cond", "scalar", bool_layout)
        make_zero = (mir.ConstBytes(0, b""),)
        cases: tuple[tuple[str, mir.Function, str], ...] = (
            (
                "leak-on-return",
                mir.Function(
                    "leak",
                    (owned_slot, flag),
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
                    (owned_slot, flag),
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
                    (owned_slot, flag),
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
                    (owned_slot, flag),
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
                "leak-before-tailcall",
                mir.Function(
                    "leak_tail",
                    (owned_slot, flag),
                    (),
                    None,
                    None,
                    (*make_zero, mir.TailCall("leak_tail", ())),
                ),
                "leaked owned locals before TailCall",
            ),
        )
        for label, fn, expected in cases:
            with self.subTest(case=label), self.assertRaises(InternalError) as raised:
                perceus.verify(mir.Program((fn,), ()))
            self.assertIn(expected, str(raised.exception))

        # Passing the same owned local to both an owned and a borrowed param must fail
        # regardless of parameter order (`(owned, borrowed)` or `(borrowed, owned)`).
        p0 = mir.LocalDecl(0, "a", "slot", span_layout)
        p1 = mir.LocalDecl(1, "b", "slot", span_layout)
        for label, borrowed_p, call_stmt in (
            (
                "alias-owned-borrowed-call",
                (1,),
                mir.Call(None, "callee", (0, 0), live_rc=()),
            ),
            (
                "alias-borrowed-owned-call",
                (0,),
                mir.Call(None, "callee", (0, 0), live_rc=()),
            ),
            (
                "alias-borrowed-owned-tailcall",
                (0,),
                mir.TailCall("callee", (0, 0)),
            ),
        ):
            callee = mir.Function(
                "callee",
                (p0, p1),
                (0, 1),
                None,
                None,
                (mir.Drop(0 if borrowed_p == (1,) else 1), mir.Return(None)),
                borrowed_params=borrowed_p,
            )
            caller = mir.Function(
                "caller",
                (owned_slot,),
                (),
                None,
                None,
                (*make_zero, call_stmt, mir.Return(None)),
            )
            with self.subTest(case=label), self.assertRaises(InternalError) as raised:
                perceus.verify(mir.Program((callee, caller), ()))
            self.assertIn("use/drop of unowned local", str(raised.exception))

    @unittest.skipUnless(HAS_TOOLS, "C compiler is required")
    def test_ufcs_inherent_impls_and_turbofish(self) -> None:
        declarations = textwrap.dedent("""\
            struct Counter { n: Int32 }
              def value(self) -> Int32 = self.n
            impl Counter =
              def bump(self, delta: Int32) -> Counter = Counter { n = self.n + delta }
              def scale(self, factor: Int32) noa -> Counter = Counter { n = self.n * factor }
              def pick<T>(self, x: T) -> T = x
            struct Box<T> { inner: T }
            for<T>
            impl Box<T> =
              def unwrap(self) -> T = self.inner
              def pair<U>(self, other: U) -> U = other
            """)
        body = textwrap.dedent("""\
            let c = Counter { n = 3 } in
            let c = Counter::bump(c, 4) in
            let c = Counter::scale(c, 2) in
            let v = Counter::value(c) in
            let p = Counter::pick::<Int32>(c, 9) in
            let b = Box { inner = 5 } in
            let u = Box<Int32>::unwrap(b) in
            let q = Box<Int32>::pair::<Int32>(b, 11) in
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
                let f1 = Convert<Float32>::convert(7) in
                let f2: Float32 = Convert::convert(8) in
                let t1: Text = (9).convert() in
                let t2: Text = Convert<Text>::convert(10) in
                let c_txt: Text = Helpers::convert_via(12) in
                show(fmt("{} {} {} {} {}", f1, f2, t1, t2, c_txt))
                """)
            self.assertEqual(
                run(main_program(body, convert_decls)),
                "7 8 int(9) int(10) int(12)\n",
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
                let v = Vec2 { x = 2.0, y = 3.0 } in
                let scaled = v.combine(4.0) in
                let ufcs = Combine<Float32>::combine(v, 3.0) in
                let dot = Combine<Vec2, Float32>::combine(v, Vec2 { x = 5.0, y = 6.0 }) in
                let dc = Helpers::double_combine(21) in
                let sc = Helpers::scale(v, 2.0) in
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
                let h = Holder { value = 99 } in
                let r1 = match Helpers::via_child(h) with | Option::Some { value } -> value | Option::None -> 0 in
                let r2 = match Helpers::forward_child(h) with | Option::Some { value } -> value | Option::None -> 0 in
                let r3 = match Helpers::via_base(h) with | Option::Some { value } -> value | Option::None -> 0 in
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
                    let _ = self.acc + item.convert() in
                    42
                """)
        with self.subTest("cross_formal_impl_bound"):
            body = textwrap.dedent("""\
                let h = Holder<Int64> { acc = 10 } in
                let n: Int32 = 5 in
                show(h.feed(n))
                """)
            self.assertEqual(run(main_program(body, feed_decls)), "42\n")

        # Regression: expected type propagates to RHS of `1 + (if c then 2 else 3)` and `Never`.
        with self.subTest("literal_and_expected_type_propagation"):
            body = textwrap.dedent("""\
                let c = true in
                let x: Int64 = 1 + (if c then 2 else 3) in
                let y: Int64 = if c then 0 else 1 + Panic::trap() in
                show(fmt("{} {}", x, y))
                """)
            self.assertEqual(run(main_program(body)), "3 0\n")

    def test_parameterized_trait_diagnostics_and_orphan_rule(self) -> None:
        cases = (
            (
                "trait C<T> = def get(self) -> T\n"
                "impl Int32: C<Int32> = def get(self) -> Int32 = 1\n"
                "impl Int32: C<Bool> = def get(self) -> Bool = true\n"
                "struct Main def main() = let x = (1).get() in ()",
                "ambiguous-method",
            ),
            (
                "trait C<T> = def get(self) -> T\n"
                "for<T> impl Int32: C<T> = def get(self) -> T = Panic::trap()\n"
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
                "struct Main def main() = let _ = Combine<Float32>::combine(M {}, 2.0) in ()",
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
                  def main() = let _ = (1).tag(Local { n = 2 }) in ()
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
            let v = Vec2 { x = 2.0, y = 3.0 } in
            let u = Vec2 { x = 4.0, y = 5.0 } in
            let m = Mat2 { a = 1.0, b = 2.0, c = 3.0, d = 4.0 } in
            let r_scale = v * 2.0 in
            let r_nested = v * (1.0 + 1.0) in
            let l_scale = 3.0 * v in
            let dot: Float32 = v * u in
            let mv = m * v in
            let fma_mv = Ops::fma(m, v, u) in
            let fma_int = Ops::fma(3, 4, 5) in
            let sq = Ops::square(6) in
            let c = true in
            let big: Int64 = (if c then 1 else 2) + 3 in
            let flt: Float32 = (if c then 1.0 else 2.0) * 0.5 in
            let neg: Int64 = -(if c then 1 else 2) in
            show(fmt("{} {} {} {} {} {} {}", r_scale.x, r_scale.y, r_nested.x, r_nested.y, l_scale.x, l_scale.y, dot));
            show(fmt("{} {} {} {} {} {} {} {} {}", mv.x, mv.y, fma_mv.x, fma_mv.y, fma_int, sq, big, flt, neg))
            """)
        self.assertEqual(
            run(main_program(body, declarations)),
            "4 6 4 6 6 9 23\n8 18 12 23 17 36 4 0.5 -1\n",
        )

    def test_prefix_cfg_selection_and_validation(self) -> None:
        host_os = vocab.host_os()
        host_arch = vocab.host_arch()
        other_os = "macos" if host_os != "macos" else "linux"
        other_arch = "aarch64" if host_arch != "aarch64" else "x86_64"
        declarations = textwrap.dedent(f"""\
            cfg(os = {host_os})
            derive(PartialEq)
            struct HostTag {{ code: Int32 }}

            cfg(os = {host_os}, arch = {host_arch})
            impl HostTag =
              def bits() -> Int32 = 64

            cfg(os = {host_os}, arch = {other_arch})
            impl HostTag =
              def bits() -> Int32 = 32

            cfg(os = {other_os})
            struct HostTag {{ missing: NoSuchType }}
              def absent() -> Text = include_str("does_not_exist.wgsl")

            struct Clock

            cfg(os = {host_os}, arch = {host_arch})
            impl Clock =
              def kind() -> Text = "active64"

            cfg(os = {host_os}, arch = {other_arch})
            impl Clock =
              def kind() -> Text = "other_arch"

            cfg(os = {other_os})
            impl Clock =
              extern def kind() -> Text from "other_os_kind"
            """)
        prog = compile_text(
            main_program(
                "let t = HostTag { code = 7 } in let _ = t == t in let _ = HostTag::bits() in let _ = Clock::kind() in ()",
                declarations,
            )
        )
        src = llvm.emit(prog).ir
        self.assertNotIn("other_os_kind", src)

        # Cross-target triple selects the matching OS extern link name.
        cross_src = main_program(
            "let _ = Clock::kind() in ()",
            textwrap.dedent("""\
                struct Clock
                cfg(os = linux)
                impl Clock =
                  extern def kind() -> Text from "linux_kind"
                cfg(os = macos)
                impl Clock =
                  extern def kind() -> Text from "macos_kind"
                cfg(os = windows)
                impl Clock =
                  extern def kind() -> Text from "windows_kind"
            """),
        )
        parsed = parser.Parser().program_from_file("main", parse(cross_src))
        mac_ir = llvm.emit(
            perceus.apply(
                mir.lower(
                    tir.elaborate(
                        parsed, "Main", vocab.build_config("aarch64-apple-darwin")
                    )
                )
            )
        ).ir
        self.assertIn('target triple = "aarch64-apple-darwin"', mac_ir)
        self.assertIn("macos_kind", mac_ir)
        self.assertNotIn("linux_kind", mac_ir)
        win_ir = llvm.emit(
            perceus.apply(
                mir.lower(
                    tir.elaborate(
                        parsed, "Main", vocab.build_config("x86_64-w64-windows-gnu")
                    )
                )
            )
        ).ir
        self.assertIn('target triple = "x86_64-w64-windows-gnu"', win_ir)
        self.assertIn("windows_kind", win_ir)
        self.assertNotIn("macos_kind", win_ir)

        # Inactive cfg-gated imports can name modules absent from disk or with OS-only errors.
        load_program(
            {
                "app/main.volute": f"""
                    import {{
                      cfg(os = {other_os})
                      platform.only {{ Handle }}
                    }}
                    struct Main
                      def main() = ()
                """
            }
        )
        load_program(
            {
                "src/platform/only.volute": """
                    export { Handle }
                    struct Handle { bad: DoesNotExist }
                """,
                "app/main.volute": f"""
                    import {{
                      cfg(os = {other_os})
                      platform.only {{ Handle }}
                    }}
                    struct Main
                      def main() = ()
                """,
            }
        )

        # Invalid cfg predicates are rejected on declarations and imports.
        invalid_cases = (
            "cfg(host = native) struct S struct Main def main() = ()",
            "cfg(os = browser) struct S struct Main def main() = ()",
            "cfg(arch = wasm32) struct S struct Main def main() = ()",
            "cfg(os = linux) cfg(arch = bad) impl Int32 = def f(self) = () struct Main def main() = ()",
            "import { cfg(os = bad) foo { Bar } } struct Main def main() = ()",
        )
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "invalid-cfg")

        # Cross-target triple parsing & Ninja `--target=` flag handling.
        for bad_triple in (
            "x86_64-linux-foo-bar",
            "x86_64--linux",
            "x86_64-linux-windows",
            "wasm32-unknown-unknown",
        ):
            with self.subTest(bad_triple=bad_triple), self.assertRaises(ValueError):
                vocab.build_config(bad_triple)
        cross_triple = (
            "aarch64-w64-windows-gnu"
            if vocab.host_arch() == "x86_64"
            else "x86_64-w64-windows-gnu"
        )
        win_cfg = vocab.build_config(cross_triple)
        loc = parse("struct Main def main() = ()").loc
        ninja_text, entry = dist.render_ninja(
            Path("Main.ll"),
            Path("Main_ffi.c"),
            Path("Main"),
            win_cfg,
            "2",
            "clang",
            loc,
        )
        self.assertEqual(entry, Path("Main.exe"))
        self.assertIn(f"--target={cross_triple}", ninja_text)
        self.assertIn("-flto", ninja_text)
        with self.assertRaises(UserError) as raised:
            dist.render_ninja(
                Path("Main.ll"),
                Path("Main_ffi.c"),
                Path("Main"),
                win_cfg,
                "0",
                "gcc",
                loc,
            )
        self.assertEqual(raised.exception.id, "tool-failed")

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
              def sum_from<n: USize>(xs: [n]Int32, i: USize, total: Int32) noa -> Int32 =
                if i >= n then total else Math::sum_from(xs, i + 1, total + xs[i])

              def sum<n: USize>(xs: [n]Int32) noa -> Int32 = Math::sum_from(xs, 0, 0)

              def dot_from<n: USize>(
                a: Buf<Int32, n>,
                b: Buf<Int32, n>,
                i: USize,
                total: Int32,
              ) noa -> Int32 =
                if i >= n then
                  total
                else
                  Math::dot_from(a, b, i + 1, total + a.data[i] * b.data[i])

              def dot<n: USize>(a: Buf<Int32, n>, b: Buf<Int32, n>) noa -> Int32 =
                Math::dot_from(a, b, 0, 0)
            """)
        with self.subTest("value_params_inference_traits_and_derive"):
            body = textwrap.dedent("""\
                let a = Buf { data = [1, 2, 3] } in
                let b: Buf<Int32, 1 + 2> = Buf { data = [4, 5, 6] } in
                let t1: Tagged<Int32, 9> = Tagged { value = 5 } in
                let t2: Tagged<Int32, 4 + 5> = Tagged { value = 5 } in
                let t3: Tagged<Int32, 9> = Tagged { value = 6 } in
                let empty_buf: Buf<Int32, 0> = Buf { data = [] } in
                let m1: MaybeArr<3> = MaybeArr::Full { data = [7, 8, 9] } in
                let m2: MaybeArr<3> = MaybeArr::Empty in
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

        # 2. Closed comptime scalar expressions: arithmetic, bitwise, conversions,
        #    `if`/`match`, and deep recursion (`K::deep(900)` without RecursionError).
        comptime_decls = textwrap.dedent("""\
            struct K
              def fib(n: USize) noa -> USize =
                if n <= 1 then n else K::fib(n - 1) + K::fib(n - 2)

              def sum_to(limit: USize) noa -> USize =
                if limit == 0 then 0 else limit + K::sum_to(limit - 1)

              def bits() noa -> USize =
                let mask: USize = ((1 << 4) | 3) & (~1) in
                (mask >> 1) + USize(Int32(4) / Int32(2))

              def deep(x: Int32) noa -> Int32 =
                if x == 0 then 1 else K::deep(x - 1)

              def deep_non_tail(x: Int32) noa -> Int32 =
                if x == 0 then 0 else 1 + K::deep_non_tail(x - 1)

            struct Tag<n: Int32>
              def value() noa -> Int32 = n
            """)
        with self.subTest("comptime_eval_bitwise_and_deep_recursion"):
            body = textwrap.dedent("""\
                let fib_arr: [K::fib(6)]Int32 = [1, 2, 3, 4, 5, 6, 7, 8] in
                let sum_arr: [K::sum_to(3)]Int32 = [1, 2, 3, 4, 5, 6] in
                let bit_arr: [K::bits()]UInt8 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] in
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
                let f: First<7> = Tag<2>::make() in
                let frame = Frame { tiles = [1, 2, 3, 4] } in
                let v = Vec { data = [10, 20] } + Vec { data = [3, 4] } in
                show(fmt("{} {} {} {}", First<7>::ok(), frame.tiles.len(), v.data[0], v.data[1]))
                """)
            self.assertEqual(
                run(main_program(body, order_decls)),
                "77 4 13 24\n",
            )

        # 4. Checked integer overflow in comptime arithmetic and conversions.
        overflow_cases = (
            "struct Small<n: UInt8> struct Main def main() = let s: Small<255 + 1> = Small {} in ()",
            "struct Small<n: USize> struct Main def main() = let s: Small<0 - 1> = Small {} in ()",
            "struct Small<n: Int8> struct Main def main() = let s: Small<-(0 - 128)> = Small {} in ()",
            "struct Small<n: Int8> struct Main def main() = let s: Small<((0 - 128) / (0 - 1))> = Small {} in ()",
            "struct Small<n: UInt8> struct Main def main() = let s: Small<UInt8(256)> = Small {} in ()",
            "struct Small<n: UInt8> struct Main def main() = let s: Small<(1 << 8)> = Small {} in ()",
        )
        for bad in overflow_cases:
            with self.subTest(overflow=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "literal-out-of-range")

        # 5. Rejected non-comptime constructs (open param arithmetic, aggregates, floats,
        #    non-noa calls, intrinsics, division by zero, bad value param type).
        not_comptime_cases = (
            "struct S<n: USize> { a: [n + 1]Int32 } struct Main def main() = ()",
            "struct Box { x: USize } struct K def f() noa -> USize = let b = Box { x = 4 } in b.x struct Main def main() = let a: [K::f()]Int32 = [1, 2, 3, 4] in ()",
            "struct K def f() -> USize = 3 struct Main def main() = let a: [K::f()]Int32 = [1, 2, 3] in ()",
            "struct K def f() noa -> USize = Panic::trap() struct Main def main() = let a: [K::f()]UInt8 = [] in ()",
            "struct Main def main() = let a: [4 / 0]Int32 = [] in ()",
            "struct Bad<x: Float32> struct Main def main() = ()",
            "struct K def f() noa -> USize = let x: Float64 = 1.0 + 2.0 in 2 struct Main def main() = let a: [K::f()]Int32 = [1, 2] in ()",
        )
        for bad in not_comptime_cases:
            with self.subTest(not_comptime=bad):
                with self.assertRaises(UserError) as raised:
                    compile_text(bad)
                self.assertEqual(raised.exception.id, "not-comptime")

        # 6. Comptime cycles are detected cleanly.
        cycle_cases = (
            "struct K def f(x: USize) noa -> USize = K::f(x) struct Main def main() = let a: [K::f(1)]Int32 = [] in ()",
            "struct A<n: Int32> struct B<n: Int32> impl A<B<1>::g()> = def f() noa -> Int32 = 1 impl B<A<1>::f()> = def g() noa -> Int32 = 1 struct Main def main() = ()",
            "struct A { xs: [A::n()]Int32 } impl A = def n() noa -> USize = let a = A { xs = [] } in 0 struct Main def main() = ()",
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
                "struct Buf<T, n: USize> { data: [n]T } struct Main def main() = let b: Buf<Int32, Int32> = Buf { data = [] } in ()",
            ),
            (
                "type-mismatch",
                "struct Buf<T, n: USize> { data: [n]T } struct Main def main() = let b: Buf<3, 4> = Buf { data = [] } in ()",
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
    def test_index_trait(self) -> None:
        declarations = textwrap.dedent("""\
            struct PairMap { k0: Text, v0: Int32, has0: Bool }
              def empty() -> PairMap = PairMap { k0 = "", v0 = 0, has0 = false }
              def set(self, key: Text, value: Int32) -> PairMap =
                PairMap { k0 = key, v0 = value, has0 = true }

            impl PairMap: Index<Text, Option<Int32>> =
              def index(self, key: Text) -> Option<Int32> =
                if self.has0 and self.k0 == key then Option::Some { value = self.v0 } else Option::None

            struct Util
              def read<C: Index<Text, Option<Int32>>>(m: C, key: Text) -> Int32 =
                match m[key] with
                  | Option::Some { value } -> value
                  | Option::None -> -1
            """)
        body = textwrap.dedent("""\
            let m = PairMap::empty() in
            let before = Util::read(m, "x") in
            let m = m.set("x", 42) in
            let after = match m["x"] with
              | Option::Some { value } -> value
              | Option::None -> -1 in
            let via_generic = Util::read(m.set("z", 7), "z") in
            show(fmt("{} {} {}", before, after, via_generic))
            """)
        self.assertEqual(run(main_program(body, declarations)), "-1 42 7\n")

        with self.assertRaises(UserError) as raised:
            compile_text(main_program('let x = "a"[0] in ()', declarations))
        self.assertEqual(raised.exception.id, "unsatisfied-bound")

    def test_builtin_generics_arc_span_ptr_and_noa(self) -> None:
        prog = elaborate_text(
            textwrap.dedent("""\
                struct Ffi
                  extern def pass_ptr(p: Ptr<Float32>) noa -> Ptr<Float32> from "ffi_pass_ptr"

                struct Main
                  def inspect(a: Arc<Int64>, s: Span<Float32>) noa -> Ptr<Float32> =
                    let _: Int64 = a.get() in
                    let _: Int64 = Arc::get(a) in
                    let _: USize = s.len() in
                    let _: USize = Span::len(s) in
                    let sub = s.subspan(0, 1) in
                    let _: Float32 = sub[0] in
                    Ffi::pass_ptr(sub.raw())

                  def main() =
                    let a1 = Arc::new(42) in
                    let a2 = Arc::new<Int64>(42) in
                    let a3 = Arc<Int64>::new(42) in
                    let a4: Arc<Int64> = Arc::new(42) in
                    let _: Bool = a2 == a3 and a3 == a4 in
                    let _: Bool = Arc::eq(a2, a3) in
                    let _: Text = Arc::display(a1) in
                    let _: Text = fmt("{}", a1) in
                    let s1 = Span::alloc(4, 1.0) in
                    let s2 = Span::alloc<Float32>(4, 1.0) in
                    let s3 = Span<Float32>::alloc(4, 1.0) in
                    let s4: Span<Float32> = Span::alloc(4, 1.0) in
                    let s5 = s2.set(0, 2.0) in
                    let _: Bool = s3 == s4 and s4 == s5 in
                    let _: Bool = Span::eq(s3, s4) in
                    let arr: [2]Float32 = [1.0, 2.0] in
                    let s6: Span<Float32> = arr.span() in
                    let _: Ptr<Float32> = Main::inspect(a2, s6) in
                    let _ = s1 in
                    ()
                """)
        )
        # Verify `arr.span()` elaborated to `tir.ArrayToSpan` with `Span<Float32>`.
        body = prog.entry.body
        assert not isinstance(
            body,
            type(None)
            | tir.ExternLink
            | tir.IntrinsicLink
            | tir.PrimUnary
            | tir.PrimBinary
            | tir.PrimConst,
        )
        found_array_to_span = False
        cur: tir.Expr = body
        while isinstance(cur, tir.Var | tir.Seq):
            init = cur.init if isinstance(cur, tir.Var) else cur.first
            if isinstance(init, tir.ArrayToSpan):
                found_array_to_span = True
                self.assertEqual(tir.describe(init.type), "Span<Float32>")
            cur = cur.rest
        self.assertTrue(found_array_to_span)
        self.assertEqual(tir.describe(tir.ArcType(tir.INT32)), "Arc<Int32>")
        self.assertEqual(tir.describe(tir.SpanType(tir.UINT8)), "Span<UInt8>")
        self.assertEqual(tir.describe(tir.PtrType(tir.FLOAT32)), "Ptr<Float32>")

        # `noa` rejects allocating built-in generic operations.
        noa_failures = (
            "struct Main def f() noa -> Arc<Int32> = Arc::new(1) def main() = ()",
            "struct Main def f() noa -> Span<Int32> = [1, 2].span() def main() = ()",
            "struct Main def f() noa -> Span<Int32> = Span::alloc(2, 0) def main() = ()",
            "struct Main def f(s: Span<Int32>) noa -> Span<Int32> = s.set(0, 1) def main() = ()",
        )
        for bad in noa_failures:
            with self.subTest(noa=bad), self.assertRaises(UserError) as raised:
                elaborate_text(bad)
            self.assertEqual(raised.exception.id, "noa-violation")

        # Built-in generic arity, kind, opacity, UFCS, orphan, and reserved-name checks.
        other_failures = (
            ("struct S { a: Arc } struct Main def main() = ()", "type-argument-count"),
            (
                "struct S { a: Arc<Int32, Bool> } struct Main def main() = ()",
                "type-argument-count",
            ),
            ("struct S { s: Span<3> } struct Main def main() = ()", "type-mismatch"),
            ("struct S { p: Ptr } struct Main def main() = ()", "type-argument-count"),
            ("struct Arc { x: Int32 } struct Main def main() = ()", "duplicate-name"),
            ("struct Span { x: Int32 } struct Main def main() = ()", "duplicate-name"),
            ("struct Ptr { x: Int32 } struct Main def main() = ()", "duplicate-name"),
            (
                "struct Main def f<Arc>(x: Arc) = () def main() = ()",
                "duplicate-name",
            ),
            (
                "struct Main def f(p: Ptr<Int32>) = let _ = p.x in () def main() = ()",
                "missing-field",
            ),
            (
                "struct Main def main() = let _ = Arc::bogus(1) in ()",
                "missing-method",
            ),
            (
                "struct Main def main() = let _ = Arc::get(123) in ()",
                "type-mismatch",
            ),
            (
                "struct Main def main() = let _ = Arc::get() in ()",
                "receiver-mismatch",
            ),
            (
                "struct Main def main() = let _ = Arc::eq() in ()",
                "receiver-mismatch",
            ),
            (
                "struct Main def main() = let _ = Arc::eq(123, 456) in ()",
                "type-mismatch",
            ),
            (
                "trait Tag = def tag(self) -> Int32 for<T> impl Ptr<T>: Tag = def tag(self) -> Int32 = 1 struct Main def main() = let _ = Ptr::tag() in ()",
                "receiver-mismatch",
            ),
            (
                "trait Tag = def tag(self) -> Int32 for<T> impl Ptr<T>: Tag = def tag(self) -> Int32 = 1 struct Main def main() = let _ = Ptr::tag(123) in ()",
                "type-mismatch",
            ),
            (
                "struct Main def f(a: Arc<Int32>) = match a with | Arc { x } -> () def main() = ()",
                "pattern-mismatch",
            ),
            (
                "struct Main def f(a: Arc<Int32>) = match a with | Arc::Some -> () def main() = ()",
                "pattern-mismatch",
            ),
            (
                "struct S impl S: Arc struct Main def main() = ()",
                "not-a-trait",
            ),
            (
                "struct Main def main() = let _ = Arc { x = 1 } in ()",
                "not-a-struct",
            ),
            (
                "struct Main def main() = let _ = Arc::Some in ()",
                "not-an-enum",
            ),
            (
                "impl Arc<Int32> = def f(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "impl Span<Int32> = def f(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "impl Ptr<Int32> = def f(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "struct Local impl Arc<Local>: Drop = def drop(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "struct K def f() noa -> USize = [1, 2].span().len() struct Main def main() = let a: [K::f()]Int32 = [] in ()",
                "noa-violation",
            ),
            (
                "struct K def f() -> USize = Arc::new(USize(1)).get() struct Main def main() = let a: [K::f()]Int32 = [] in ()",
                "not-comptime",
            ),
        )
        for bad, err_id in other_failures:
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                elaborate_text(bad)
            self.assertEqual(raised.exception.id, err_id)

        # User trait impls on `Arc<T>` / `Ptr<T>` resolve via bare UFCS too,
        # and `Ptr<T>` inside structs / `Option<Ptr<T>>` lowers cleanly through MIR and C.
        ptr_prog = compile_text(
            textwrap.dedent("""\
                trait Tag =
                  def tag(self) noa -> Int32

                for<T>
                impl Ptr<T>: Tag =
                  def tag(self) noa -> Int32 = 7

                struct Wrap { p: Ptr<Float32>, opt: Option<Ptr<Float32>> }

                struct Ffi
                  extern def make_ptr() noa -> Ptr<Float32> from "ffi_make_ptr"
                  extern def take_ptr(p: Ptr<Float32>) noa from "ffi_take_ptr"

                struct Main
                  def main() =
                    let p = Ffi::make_ptr() in
                    let _ = Ptr::tag(p) in
                    let w = Wrap { p = p, opt = Option::Some { value = p } } in
                    Ffi::take_ptr(w.p);
                    match w.opt with
                      | Option::Some { value } -> Ffi::take_ptr(value)
                      | Option::None -> ()
                """)
        )
        ptr_ir = llvm.emit(ptr_prog).ir
        self.assertIn('declare ptr @"ffi_make_ptr"()', ptr_ir)
        self.assertIn('declare void @"ffi_take_ptr"(ptr', ptr_ir)
        self.assertIn("store ptr", ptr_ir)
        self.assertIn("load ptr", ptr_ir)

    def test_drop_trait_resolution_and_diagnostics(self) -> None:
        prog = elaborate_text(
            textwrap.dedent("""\
                struct Handle { fd: Int32 }
                impl Handle: Drop =
                  def drop(self) = ()

                struct Quiet { id: Int32 }
                impl Quiet: Drop =
                  def drop(self) noa = ()

                struct Holder<T> { item: T }
                for<T: Eq>
                impl Holder<T>: Drop =
                  def drop(self) = ()

                struct Plain { x: Int32 }

                struct Main
                  def probe(
                    h: Handle,
                    q: Quiet,
                    b: Holder<Int32>,
                    f: Holder<Float64>,
                    p: Plain,
                  ) = ()
                  def main() = ()
                """)
        )
        main_impl = prog.entry.owner
        assert isinstance(main_impl, tir.ImplDecl)
        probe = main_impl.methods["probe"]
        handle_ty, quiet_ty, holder_ty, float_holder_ty, plain_ty = (
            ty for _, ty in probe.params
        )

        h_drop = tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, handle_ty)
        assert h_drop is not None
        self.assertEqual(h_drop[0].name, "drop")
        self.assertFalse(h_drop[0].noa)
        self.assertEqual(h_drop[2], ())

        q_drop = tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, quiet_ty)
        assert q_drop is not None
        self.assertTrue(q_drop[0].noa)

        b_drop = tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, holder_ty)
        assert b_drop is not None
        self.assertEqual(b_drop[2], (tir.INT32,))

        self.assertIsNone(
            tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, float_holder_ty)
        )

        self.assertIsNone(
            tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, plain_ty)
        )
        self.assertIsNone(
            tir.resolve_drop_impl(prog.impls_by_trait, prog.drop_trait, tir.INT32)
        )

        failures = (
            (
                "struct S impl S: Drop struct Main def main() = ()",
                "missing-implementation",
            ),
            (
                "struct S impl S: Drop = def drop(self) -> Int32 = 0 struct Main def main() = ()",
                "signature-mismatch",
            ),
            (
                "impl Int32: Drop = def drop(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "for<T> impl Arc<T>: Drop = def drop(self) = () struct Main def main() = ()",
                "orphan-impl",
            ),
            (
                "struct S impl S: Drop = def drop(self) = () impl S: Drop = def drop(self) = () struct Main def main() = ()",
                "overlapping-impls",
            ),
        )
        for bad, err_id in failures:
            with self.subTest(bad=bad), self.assertRaises(UserError) as raised:
                elaborate_text(bad)
            self.assertEqual(raised.exception.id, err_id)

        # Cyclic conditional `Drop` bounds raise `bound-cycle` rather than `RecursionError`.
        cyclic_prog = elaborate_text(
            textwrap.dedent("""\
                trait A
                trait B
                for<T: B> impl T: A
                for<T: A> impl T: B
                struct Cyclic<T> { x: T }
                for<T: A> impl Cyclic<T>: Drop =
                  def drop(self) = ()
                struct Main
                  def probe(c: Cyclic<Int32>) = ()
                  def main() = ()
                """)
        )
        cyclic_owner = cyclic_prog.entry.owner
        assert isinstance(cyclic_owner, tir.ImplDecl)
        cyclic_ty = cyclic_owner.methods["probe"].params[0][1]
        with self.assertRaises(UserError) as raised:
            tir.resolve_drop_impl(
                cyclic_prog.impls_by_trait, cyclic_prog.drop_trait, cyclic_ty
            )
        self.assertEqual(raised.exception.id, "bound-cycle")

    def test_natural_c_alignment_layouts(self) -> None:
        prog = elaborate_text(
            textwrap.dedent("""\
                struct Empty
                struct Padded { a: UInt8, b: Int64 }
                struct Trailing { a: Int64, b: UInt8 }
                struct Mixed { a: UInt8, b: Int16, c: UInt8 }
                struct Inner { x: Int32, y: UInt8 }
                struct Nested { a: UInt8, inner: Inner }
                enum Single
                  | Only { a: UInt8, b: Int64 }
                enum Dir
                  | North
                  | South
                enum Tagged
                  | Small { a: UInt8 }
                  | Big { b: Int64 }
                enum MixedEnum
                  | Wide { a: UInt8, b: Int64 }
                  | Narrow { c: Int32 }
                enum List<T>
                  | Nil
                  | Cons { head: T, tail: Arc<List<T>> }

                struct Main
                  def probe(
                    e: Empty,
                    p: Padded,
                    t: Trailing,
                    m: Mixed,
                    i: Inner,
                    n: Nested,
                    sg: Single,
                    dr: Dir,
                    tg: Tagged,
                    me: MixedEnum,
                    arr: [3]Trailing,
                    empty_arr: [0]Int64,
                    unit_arr: [3]Unit,
                    arc: Arc<Int64>,
                    sp: Span<Int64>,
                    ptr: Ptr<Int64>,
                    lst: List<Int32>,
                  ) = ()
                  def main() = ()
                """)
        )
        lowerer = mir.Lowerer(prog)
        main_impl = prog.entry.owner
        assert isinstance(main_impl, tir.ImplDecl)
        tys = dict(main_impl.methods["probe"].params)

        empty = lowerer.layout_of(tys["e"])
        self.assertEqual((empty.size, empty.align, empty.zero_size), (0, 1, True))

        padded = lowerer.layout_of(tys["p"])
        self.assertEqual(
            (padded.size, padded.align, padded.case_offsets), (16, 8, ((0, 8),))
        )

        trailing = lowerer.layout_of(tys["t"])
        self.assertEqual(
            (trailing.size, trailing.align, trailing.case_offsets), (16, 8, ((0, 8),))
        )

        mixed = lowerer.layout_of(tys["m"])
        self.assertEqual(
            (mixed.size, mixed.align, mixed.case_offsets), (6, 2, ((0, 2, 4),))
        )

        inner = lowerer.layout_of(tys["i"])
        self.assertEqual(
            (inner.size, inner.align, inner.case_offsets), (8, 4, ((0, 4),))
        )

        nested = lowerer.layout_of(tys["n"])
        self.assertEqual(
            (nested.size, nested.align, nested.case_offsets), (12, 4, ((0, 4),))
        )

        single = lowerer.layout_of(tys["sg"])
        self.assertEqual(
            (single.size, single.align, single.tag_size, single.case_offsets),
            (16, 8, 0, ((0, 8),)),
        )

        direction = lowerer.layout_of(tys["dr"])
        self.assertEqual(
            (direction.size, direction.align, direction.tag_size), (4, 4, 4)
        )

        tagged = lowerer.layout_of(tys["tg"])
        self.assertEqual(
            (tagged.size, tagged.align, tagged.tag_size, tagged.case_offsets),
            (16, 8, 4, ((4,), (8,))),
        )

        mixed_enum = lowerer.layout_of(tys["me"])
        self.assertEqual(
            (
                mixed_enum.size,
                mixed_enum.align,
                mixed_enum.tag_size,
                mixed_enum.case_offsets,
            ),
            (16, 8, 4, ((4, 8), (4,))),
        )

        arr = lowerer.layout_of(tys["arr"])
        self.assertEqual((arr.size, arr.align), (48, 8))

        empty_arr = lowerer.layout_of(tys["empty_arr"])
        self.assertEqual((empty_arr.size, empty_arr.align), (0, 1))

        unit_arr = lowerer.layout_of(tys["unit_arr"])
        self.assertEqual((unit_arr.size, unit_arr.align), (0, 1))

        arc = lowerer.layout_of(tys["arc"])
        self.assertEqual((arc.size, arc.align, arc.scalar), (8, 8, "ptr"))
        self.assertIsInstance(arc.rc, mir.RcArc)

        sp = lowerer.layout_of(tys["sp"])
        self.assertEqual((sp.size, sp.align, sp.scalar), (24, 8, None))
        self.assertIsInstance(sp.rc, mir.RcSpan)

        ptr = lowerer.layout_of(tys["ptr"])
        self.assertEqual((ptr.size, ptr.align, ptr.scalar, ptr.rc), (8, 8, "ptr", None))

        lst = lowerer.layout_of(tys["lst"])
        self.assertEqual(
            (lst.size, lst.align, lst.tag_size, lst.case_offsets),
            (16, 8, 4, ((), (4, 8))),
        )
        assert isinstance(lst.rc, mir.RcCases)
        self.assertEqual(len(lst.rc.cases), 1)
        self.assertEqual(lst.rc.cases[0][0], 1)
        self.assertIsInstance(lst.rc.cases[0][1], mir.RcArc)
        assert isinstance(lst.rc.cases[0][1], mir.RcArc)
        self.assertEqual(lst.rc.cases[0][1].offset, 8)

        with self.assertRaises(UserError) as raised:
            compile_text(
                "struct Cycle { next: Cycle } struct Main def f(c: Cycle) = () def main() = Main::f(Panic::trap())"
            )
        self.assertEqual(raised.exception.id, "infinite-size")
        self.assertIn("Arc<Cycle>", raised.exception.message)

    @unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
    def test_llvm_tailcc_lto_and_host_ref_ffi(self) -> None:
        assert CLANG is not None
        # Internal functions use `tailcc`; exported `volute_main` and `extern def` use `ccc`.
        prog = compile_text(
            textwrap.dedent("""\
                struct Math
                  def add1(x: Int32) noa -> Int32 = x + 1
                struct Main
                  def main() -> Int32 = Math::add1(41)
                """)
        )
        unit = llvm.emit(prog)
        self.assertIn("define internal tailcc i32", unit.ir)
        self.assertIn('define i32 @"volute_main"()', unit.ir)
        self.assertNotIn('define tailcc i32 @"volute_main"', unit.ir)

        # `-O2` builds cleanly with `-flto` across `.ll`, `_ffi.c`, and `volute_runtime.c`.
        with tempfile.TemporaryDirectory() as directory:
            entry_bin = dist.build(
                compile_text(main_program('show(fmt("lto={}", 21 + 21))')),
                Path(directory) / "lto_bin",
                opt_level="2",
            )
            res = subprocess.run(
                (str(entry_bin),), capture_output=True, text=True, check=True
            )
            self.assertEqual(res.stdout, "lto=42\n")
            self.assertEqual(res.stderr, "")

        # `struct extern` (`VoluteHostRef`) and `Option<ExternStruct>` round-trip via `_ffi.c`.
        ffi_prog = compile_text(
            textwrap.dedent("""\
                struct extern Handle
                  extern def open(id: Int32) -> Handle from "host_open"
                  extern def maybe_open(id: Int32) -> Option<Handle> from "host_maybe_open"
                  extern def read(self) noa -> Int32 from "host_read"
                  extern def probe(h: Option<Handle>) noa -> Int32 from "host_probe"

                struct Main
                  def main() -> Int32 =
                    let h = Handle::open(10) in
                    let a = Handle::maybe_open(20) in
                    let b = Handle::maybe_open(0) in
                    h.read() + Handle::probe(a) + Handle::probe(b)
                """)
        )
        ffi_unit = llvm.emit(ffi_prog)
        self.assertIn("VoluteHostRef *out", ffi_unit.ffi)
        self.assertIn("host_open(", ffi_unit.ffi)
        self.assertIn("host_maybe_open(", ffi_unit.ffi)
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            ll_file = d / "main.ll"
            ffi_file = d / "main_ffi.c"
            h_file = d / "main.h"
            host_file = d / "host.c"
            driver_file = d / "driver.c"
            ll_file.write_text(ffi_unit.ir, encoding="utf-8")
            ffi_file.write_text(ffi_unit.ffi, encoding="utf-8")
            h_file.write_text(ffi_unit.header, encoding="utf-8")
            host_file.write_text(
                textwrap.dedent("""\
                    #include <stdint.h>
                    #include "volute_runtime.h"
                    static int32_t slots[32];
                    static void noop_release(void *p) { (void)p; }
                    VoluteHostRef host_open(uint32_t id) {
                        slots[id] = (int32_t)id;
                        VoluteHostRef r = { &slots[id], noop_release };
                        return r;
                    }
                    VoluteHostRef host_maybe_open(uint32_t id) {
                        if (id == 0) {
                            VoluteHostRef r = { NULL, NULL };
                            return r;
                        }
                        return host_open(id);
                    }
                    uint32_t host_read(void *p) {
                        return (uint32_t)(*(int32_t *)p);
                    }
                    uint32_t host_probe(void *p) {
                        return p ? (uint32_t)(*(int32_t *)p) : 5u;
                    }
                    """),
                encoding="utf-8",
            )
            driver_file.write_text(
                textwrap.dedent("""\
                    #include <inttypes.h>
                    #include <stdio.h>
                    #include "main.h"
                    int main(void) {
                        printf("%" PRId32 "\\n", (int32_t)volute_main());
                        return 0;
                    }
                    """),
                encoding="utf-8",
            )
            exe = d / "ffi_exe"
            rt = dist.runtime_dir()
            subprocess.run(
                (
                    CLANG,
                    f"--target={ffi_prog.config.triple}",
                    "-DVOLUTE_NO_MAIN",
                    f"-I{d}",
                    f"-I{rt}",
                    str(ll_file),
                    str(ffi_file),
                    str(host_file),
                    str(rt / "volute_runtime.c"),
                    str(driver_file),
                    "-lm",
                    "-o",
                    str(exe),
                ),
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run(
                (str(exe),), check=True, capture_output=True, text=True
            )
            self.assertEqual(res.stdout.strip(), "35")

            # `ExternRef` returning `{ NULL, NULL }` traps cleanly at runtime.
            null_prog = compile_text(
                textwrap.dedent("""\
                    struct extern Handle
                      extern def open_null(id: Int32) -> Handle from "host_maybe_open"
                    struct Main
                      def main() = let _ = Handle::open_null(0) in ()
                    """)
            )
            null_unit = llvm.emit(null_prog)
            (d / "null.ll").write_text(null_unit.ir, encoding="utf-8")
            (d / "null_ffi.c").write_text(null_unit.ffi, encoding="utf-8")
            null_exe = d / "null_exe"
            subprocess.run(
                (
                    CLANG,
                    f"--target={null_prog.config.triple}",
                    f"-I{rt}",
                    str(d / "null.ll"),
                    str(d / "null_ffi.c"),
                    str(host_file),
                    str(rt / "volute_runtime.c"),
                    "-lm",
                    "-o",
                    str(null_exe),
                ),
                check=True,
                capture_output=True,
                text=True,
            )
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run((str(null_exe),), check=True, capture_output=True)

        # Signed narrow ints (`Int8`/`Int16`) are sign-extended in the C ABI (`i32`),
        # and extern `Bool`/narrow-int returns are normalized.
        self.assertEqual(
            execute(compile_text("struct Main def main() -> Int8 = Int8(0) - Int8(1)")),
            "-1",
        )
        self.assertEqual(
            execute(
                compile_text("struct Main def main() -> Int16 = Int16(0) - Int16(1)")
            ),
            "-1",
        )
        narrow_prog = compile_text(
            textwrap.dedent("""\
                struct Host
                  extern def dirty_bool() noa -> Bool from "host_dirty_bool"
                  extern def dirty_i8() noa -> Int8 from "host_dirty_i8"
                  extern def dirty_u8() noa -> UInt8 from "host_dirty_u8"
                  extern def dirty_i16() noa -> Int16 from "host_dirty_i16"
                  extern def echo_i8(x: Int8) noa -> Int32 from "host_echo_i8"
                struct Main
                  def main() -> Int32 =
                    let b = if Host::dirty_bool() then 1000 else 0 in
                    let i8 = Host::dirty_i8() in
                    let u8 = Host::dirty_u8() in
                    let i16 = Host::dirty_i16() in
                    b + Host::echo_i8(i8) + Int32(u8) + Int32(i16)
                """)
        )
        narrow_unit = llvm.emit(narrow_prog)
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            (d / "n.ll").write_text(narrow_unit.ir, encoding="utf-8")
            (d / "n_ffi.c").write_text(narrow_unit.ffi, encoding="utf-8")
            (d / "n.h").write_text(narrow_unit.header, encoding="utf-8")
            (d / "host.c").write_text(
                textwrap.dedent("""\
                    #include <stdint.h>
                    uint32_t host_dirty_bool(void) { return 42u; }
                    uint32_t host_dirty_i8(void) { return 0x123400FFu; }
                    uint32_t host_dirty_u8(void) { return 0xABCD0005u; }
                    uint32_t host_dirty_i16(void) { return 0x1234FFFEu; }
                    uint32_t host_echo_i8(uint32_t x) { return (int32_t)x == -1 ? 10u : 0u; }
                    """),
                encoding="utf-8",
            )
            (d / "driver.c").write_text(
                textwrap.dedent("""\
                    #include <inttypes.h>
                    #include <stdio.h>
                    #include "n.h"
                    int main(void) {
                        printf("%" PRId32 "\\n", (int32_t)volute_main());
                        return 0;
                    }
                    """),
                encoding="utf-8",
            )
            exe = d / "narrow_exe"
            rt = dist.runtime_dir()
            subprocess.run(
                (
                    CLANG,
                    f"--target={narrow_prog.config.triple}",
                    "-DVOLUTE_NO_MAIN",
                    f"-I{d}",
                    f"-I{rt}",
                    str(d / "n.ll"),
                    str(d / "n_ffi.c"),
                    str(d / "host.c"),
                    str(rt / "volute_runtime.c"),
                    str(d / "driver.c"),
                    "-lm",
                    "-o",
                    str(exe),
                ),
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run(
                (str(exe),), check=True, capture_output=True, text=True
            )
            # 1000 (bool) + 10 (echo_i8(-1)) + 5 (u8) + (-2) (i16) = 1013
            self.assertEqual(res.stdout.strip(), "1013")

        # Duplicate/colliding/reserved extern link names raise ValueError (mapped to `extern-signature`),
        # while compatible `Handle` + `Option<Handle>` share one `_ffi.c` wrapper.
        dedup_unit = llvm.emit(
            compile_text(
                textwrap.dedent("""\
                    struct extern Handle
                      extern def open(id: Int32) -> Handle from "same_open"
                      extern def try_open(id: Int32) -> Option<Handle> from "same_open"
                    struct Main
                      def main() =
                        let _ = Handle::open(1) in
                        let _ = Handle::try_open(2) in
                        ()
                    """)
            )
        )
        self.assertEqual(dedup_unit.ffi.count("void volute_ffi_"), 2)  # proto + def
        self.assertNotIn("volute_ffi_1", dedup_unit.ffi)

        bad_externs = (
            'struct A extern def f(x: Int32) from "dup" extern def g(x: Int64) from "dup" struct Main def main() = A::f(1); A::g(1)',
            'struct extern H extern def f() -> H from "dup" struct A extern def g() -> Int32 from "dup" struct Main def main() = let _ = H::f() in let _ = A::g() in ()',
            'struct extern H extern def f(x: Int32) -> H from "dup" extern def g(x: Int64) -> H from "dup" struct Main def main() = let _ = H::f(1) in let _ = H::g(1) in ()',
            'struct A extern def f() from "return" struct Main def main() = A::f()',
            'struct A extern def f() from "volute_main" struct Main def main() = A::f()',
            'struct A extern def f() from "volute_ffi_0" struct Main def main() = A::f()',
        )
        for bad in bad_externs:
            with self.subTest(bad_extern=bad), self.assertRaises(ValueError):
                llvm.emit(compile_text(bad))

        # Internal function whose sanitized name matches an extern link_name does not collide.
        collide_unit = llvm.emit(
            compile_text(
                textwrap.dedent("""\
                    struct Ext
                      extern def call() from "volute_main_Foo_bar"
                    struct Foo
                      def bar() = Ext::call()
                    struct Main
                      def main() = Foo::bar()
                    """)
            )
        )
        self.assertIn('declare void @"volute_main_Foo_bar"()', collide_unit.ir)
        self.assertIn(
            'define internal tailcc void @"volute_main_Foo_bar_1"()', collide_unit.ir
        )

        # `returns_never` functions and calls terminate blocks with `unreachable` (no `ret void`).
        never_unit = llvm.emit(
            compile_text(
                textwrap.dedent("""\
                    struct Die
                      extern def die() -> Never from "host_die"
                    struct S { x: Int32 }
                    struct Main
                      def wrap() -> Never = Die::die()
                      def pick(c: Bool) -> S = if c then Main::wrap() else S { x = 1 }
                      def main() -> S = Main::pick(false)
                    """)
            )
        )
        self.assertIn("unreachable", never_unit.ir)
        self.assertIn("volute_main_result", never_unit.header)
        # Aggregate-returning `main()` runs cleanly through `volute_run()`.
        self.assertEqual(
            run(
                textwrap.dedent("""\
                    struct S { x: Int32, y: Int64 }
                    struct Main
                      def main() -> S = S { x = 1, y = 2 }
                    """)
            ),
            "",
        )

        # 64-bit saturating float-to-int and Int64 MIN / -1 & % -1 edge cases.
        self.assertEqual(
            run(
                main_program(
                    textwrap.dedent("""\
                        let nan = 0.0 / 0.0 in
                        let inf = 1.0 / 0.0 in
                        let ninf = -1.0 / 0.0 in
                        let f32_big: Float32 = 1.0e30 in
                        let min64: Int64 = -9223372036854775808 in
                        show(fmt(
                          "{} {} {} {} {} {} {} {}",
                          Int64(nan),
                          Int64(inf),
                          Int64(ninf),
                          UInt64(nan),
                          UInt64(inf),
                          UInt64(ninf),
                          Int64(f32_big),
                          min64 % -1,
                        ))
                        """)
                )
            ),
            "0 9223372036854775807 -9223372036854775808 0 18446744073709551615 0 9223372036854775807 0\n",
        )
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "let min64: Int64 = -9223372036854775808 in show(min64 / -1)"
                )
            )

    @unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
    def test_perceus_arc_span_cow_and_drop(self) -> None:
        # 1. `Arc<T>`, `Span<T>`, `arr.span()`, `subspan`, unique & shared COW `set`,
        #    duplicate operands, RC-bearing spans, and zero leaks.
        declarations = textwrap.dedent("""\
            struct Pair<T> { a: T, b: T }
            struct Ops
              def dup_use(a: Arc<Int32>, b: Arc<Int32>) -> Int32 = a.get() + b.get()
              def ignore(unused: Arc<Text>, keep: Int32) -> Int32 = keep
              def fill_span(s: Span<Int32>, i: USize, n: USize) -> Span<Int32> =
                if i >= n then s else Ops::fill_span(s.set(i, Int32(i * 10)), i + 1, n)
            """)
        body = textwrap.dedent("""\
            let x = Arc::new(21) in
            let dup_sum = Ops::dup_use(x, x) in
            let p = Pair { a = Arc::new(fmt("v{}", 1)), b = Arc::new(fmt("v{}", 2)) } in
            let ign = Ops::ignore(Arc::new(fmt("drop{}", 99)), 7) in
            let a1 = [1, 2, 3, 4].span() in
            let a2 = a1.set(1, 20) in
            let a3 = a2.set(2, 30) in
            let s0 = Span::alloc(5, 0) in
            let s1 = Ops::fill_span(s0, 0, 5) in
            let sub = s1.subspan(1, 3) in
            let sub_cow = sub.set(1, 999) in
            let empty_sub = s1.subspan(2, 0) in
            let zero_rc = Span::alloc(0, fmt("zero{}", 1)) in
            let ts = Span::alloc(3, fmt("hi{}", 1)) in
            let ts2 = ts.set(1, fmt("bye{}", 2)) in
            let br = if true then p.a.get() else p.b.get() in
            show(fmt(
              "{} {} {} {} {} {} {} {} {} {} {} {}",
              dup_sum,
              ign,
              a1[1],
              a3[1] + a3[2],
              s1[2],
              sub[1],
              sub_cow[1],
              empty_sub.len(),
              zero_rc.len(),
              ts[1],
              ts2[1],
              br,
            ))
            """)
        self.assertEqual(
            run(main_program(body, declarations)),
            "42 7 2 50 20 20 999 0 0 hi1 bye2 v1\n",
        )
        # OOB traps on `subspan` (including overflow-safe `start + len`) and `set`.
        for bad in (
            "let s = [1, 2, 3].span() in let _ = s.subspan(2, 2) in ()",
            "let s = [1, 2, 3].span() in let _ = s.subspan(1, 18446744073709551615) in ()",
            "let s = [1, 2].span() in let _ = s.set(2, 9) in ()",
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run(main_program(bad))

        # 2. `Drop` trait runtime execution order: value `Drop`, zero-field `Drop`,
        #    shared `Arc<Guard>` dropping exactly once, `Span<Guard>::set` dropping
        #    replaced element, and `Guard` with inner RC `Text` leaking zero bytes.
        drop_program = textwrap.dedent("""\
            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"

            struct Guard { id: Int32, label: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({}:{})\\n", self.id, self.label))

            struct ScopeTag
            impl ScopeTag: Drop =
              def drop(self) = Print::print("scope_end\\n")

            struct Main
              def touch(a: Arc<Guard>, b: Arc<Guard>) -> Int32 = a.get().id + b.get().id
              def main() =
                let _ = ScopeTag {} in
                let shared = Arc::new(Guard { id = 1, label = fmt("s{}", 1) }) in
                let _ = Main::touch(shared, shared) in
                let gs = [
                  Guard { id = 2, label = fmt("a{}", 2) },
                  Guard { id = 3, label = fmt("b{}", 3) },
                ].span() in
                let gs = gs.set(0, Guard { id = 4, label = fmt("c{}", 4) }) in
                Print::print(fmt("len={}\\n", gs.len()))
            """)
        self.assertEqual(
            run(drop_program),
            "scope_end\n"
            "drop(1:s1)\n"
            "drop(1:s1)\n"
            "drop(1:s1)\n"
            "drop(2:a2)\n"
            "drop(4:c4)\n"
            "drop(3:b3)\n"
            "len=2\n",
        )
        # Shared `Arc<Guard>` without `.get()` copies drops `Guard` strictly ONCE!
        arc_once_program = textwrap.dedent("""\
            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"

            struct Guard { id: Int32, label: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({}:{})\\n", self.id, self.label))

            struct Main
              def keep_both(a: Arc<Guard>, b: Arc<Guard>) =
                Print::print("inside\\n");
                let _ = a in
                let _ = b in
                Print::print("done\\n")
              def main() =
                let g = Arc::new(Guard { id = 7, label = fmt("once{}", 7) }) in
                Main::keep_both(g, g)
            """)
        self.assertEqual(
            run(arc_once_program),
            "inside\ndrop(7:once7)\ndone\n",
        )
        # `Span::raw()` keeps its backing `Span<T>` alive across `Ptr<T>` uses
        # (both straight-line and merged across `if` branches, and when `s` is
        # simultaneously passed by value alongside `s.raw()`).
        raw_lifetime = textwrap.dedent("""\
            struct Guard { id: Int32 }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.id))

            struct Sum
              def make(n: Int32) -> Span<Int32> =
                Span::alloc<Int32>(3, n).set(1, n + 10).set(2, n + 20)
              def both(p: Ptr<Int32>, s: Span<Int32>) -> Int32 =
                let _ = p in
                s[0] + s[1] + s[2]
              def use_guard_ptr(p: Ptr<Guard>) =
                let _ = p in
                Print::print("used\\n")
              def branch_raw(cond: Bool) =
                let s1 = [Guard { id = 1 }].span() in
                let s2 = [Guard { id = 2 }].span() in
                let p = if cond then s1.raw() else s2.raw() in
                Sum::use_guard_ptr(p)
            """)
        self.assertEqual(
            run(
                main_program(
                    "let s = Sum::make(5) in show(Sum::both(s.raw(), s)); Sum::branch_raw(true)",
                    raw_lifetime,
                )
            ),
            "45\nused\ndrop(1)\ndrop(2)\n",
        )
        # Aborting `if` branch with a non-never call while an RC local is live in sibling branch.
        abort_branch = textwrap.dedent("""\
            struct Guarded
              def pick(ok: Bool, msg: Text) -> Text =
                if ok then
                  msg
                else
                  ( Print::print("err\\n");
                    Panic::trap() )
            """)
        self.assertEqual(
            run(
                main_program(
                    'show(Guarded::pick(true, fmt("ok{}", 1)))',
                    abort_branch,
                )
            ),
            "ok1\n",
        )
        # Destructuring `let Handle { ... } = self` and rebinding `let h = self` inside
        # `Drop::drop(self)` must NOT re-arm `Drop::drop` into infinite recursion.
        drop_destructure = textwrap.dedent("""\
            struct Print
              extern def print(text: Text) from "volute_runtime__print_utf8"

            struct Handle { id: Int32, name: Text }
            impl Handle: Drop =
              def drop(self) =
                let h = self in
                let Handle { id, name } = h in
                Print::print(fmt("free({}:{})\\n", id, name))

            struct Tag
            impl Tag: Drop =
              def drop(self) =
                let t = self in
                let _ = t in
                Print::print("tag\\n")

            struct Main
              def main() =
                let _ = Handle { id = 9, name = fmt("h{}", 9) } in
                let _ = Tag {} in
                Print::print("end\\n")
            """)
        self.assertEqual(run(drop_destructure), "free(9:h9)\ntag\nend\n")
        # `extern def drop(self)` inside `impl ...: Drop` is rejected at elaboration.
        with self.assertRaises(UserError) as err:
            elaborate_text(
                textwrap.dedent("""\
                    struct Bad
                    impl Bad: Drop =
                      extern def drop(self) from "c_bad_drop"
                    struct Main
                      def main() = ()
                    """)
            )
        self.assertEqual(err.exception.id, "extern-signature")
        # `impl <ExternStruct>: Drop` is rejected at elaboration.
        with self.assertRaises(UserError) as err2:
            elaborate_text(
                textwrap.dedent("""\
                    struct extern HostObj
                    impl HostObj: Drop =
                      def drop(self) = ()
                    struct Main
                      def main() = ()
                    """)
            )
        self.assertEqual(err2.exception.id, "extern-signature")

    @unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
    def test_tco_and_constant_stack_drop_at_o0(self) -> None:
        # 1. 1,000,000-deep self-TCO + unique COW `Span::set` + nested `let` Move chain at `-O0`.
        self_tco = textwrap.dedent("""\
            struct Loop
              def sum_and_cow(n: Int64, acc: Int64, buf: Span<Int64>) -> Int64 =
                if n == 0 then
                  acc + buf[0]
                else
                  let a =
                    let b = Loop::sum_and_cow(n - 1, acc + n, buf.set(0, n)) in
                    b
                  in
                  a
            """)
        self.assertEqual(
            run(
                main_program(
                    "let b = Span::alloc<Int64>(1, 0) in show(Loop::sum_and_cow(1000000, 0, b))",
                    self_tco,
                )
            ),
            "500000500001\n",
        )

        # 2. 1,000,000-deep mismatched-arity mutual-TCO with aggregate `Span<Int64>` at `-O0`.
        mutual_tco = textwrap.dedent("""\
            struct Mutual
              def even(n: Int64, buf: Span<Int64>) -> Int64 =
                if n == 0 then
                  buf[0]
                else
                  Mutual::odd(n - 1, buf, 1, 2)

              def odd(n: Int64, buf: Span<Int64>, a: Int64, b: Int64) -> Int64 =
                if n == 0 then
                  a + b
                else
                  Mutual::even(n - 1, buf.set(0, buf[0] + a))
            """)
        self.assertEqual(
            run(
                main_program(
                    "let b = Span::alloc<Int64>(1, 10) in show(Mutual::even(1000000, b))",
                    mutual_tco,
                )
            ),
            "500010\n",
        )

        # 3. 1,000,000-node self-recursive `List<Int64>` built & dropped in O(1) stack at `-O0`.
        list_drop = textwrap.dedent("""\
            enum List<T>
              | Nil
              | Cons { head: T, tail: Arc<List<T>> }

            struct Lists
              def build(n: Int64, acc: Arc<List<Int64>>) -> Arc<List<Int64>> =
                if n == 0 then
                  acc
                else
                  Lists::build(n - 1, Arc::new(List::Cons { head = n, tail = acc }))

              def head_or_zero(xs: Arc<List<Int64>>) -> Int64 =
                match xs.get() with
                  | List::Nil -> 0
                  | List::Cons { head, tail = _ } -> head
            """)
        self.assertEqual(
            run(
                main_program(
                    "let xs = Lists::build(1000000, Arc::new(List<Int64>::Nil)) in show(Lists::head_or_zero(xs))",
                    list_drop,
                )
            ),
            "1\n",
        )

        # 4. 500,000-node mutually-recursive `EvenNode` <-> `OddNode` dropped in O(1) stack at `-O0`.
        mutual_drop = textwrap.dedent("""\
            enum EvenNode
              | End
              | More { v: Int32, next: Arc<OddNode> }

            enum OddNode
              | Stop
              | Next { a: Int32, b: Int32, next: Arc<EvenNode> }

            struct Chain
              def build_even(n: Int32, acc: Arc<EvenNode>) -> Arc<EvenNode> =
                if n == 0 then
                  acc
                else
                  Chain::build_odd(n - 1, Arc::new(OddNode::Next { a = n, b = n, next = acc }))

              def build_odd(n: Int32, acc: Arc<OddNode>) -> Arc<EvenNode> =
                if n == 0 then
                  Arc::new(EvenNode::More { v = 0, next = acc })
                else
                  Chain::build_even(n - 1, Arc::new(EvenNode::More { v = n, next = acc }))
            """)
        self.assertEqual(
            run(
                main_program(
                    "let c = Chain::build_even(500000, Arc::new(EvenNode::End)) in let _ = c in show(1)",
                    mutual_drop,
                )
            ),
            "1\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
    def test_phase5_optimizations(self) -> None:
        # 1. Nullable-pointer optimization (`Option<Arc<T>>`, `Option<Cont<T>>`,
        #    and custom non-empty-first 2-case enum = 8-byte scalar `"ptr"`).
        nullable_decls = textwrap.dedent("""\
            enum Maybe
              | Just { value: Arc<Int64> }
              | Empty

            struct PairOpt { opt: Option<Arc<Int64>>, n: Int64 }
            struct PairMaybe { m: Maybe, n: Int64 }

            struct OptOps
              def touch(
                a: Option<Arc<Int64>>,
                b: PairOpt,
                c: PairMaybe,
                d: Option<Cont<Int32>>,
              ) -> Int64 =
                let x: Int64 = match a with | Option::None -> 0 | Option::Some { value } -> value.get() in
                let y: Int64 = match b.opt with | Option::None -> 0 | Option::Some { value } -> value.get() in
                let z: Int64 = match c.m with | Maybe::Empty -> 0 | Maybe::Just { value } -> value.get() in
                let _ = d in
                x + y + z + b.n + c.n
            """)
        nullable_prog = compile_text(
            main_program(
                "let a: Option<Arc<Int64>> = Option::Some { value = Arc::new(10) } in "
                "let b = PairOpt { opt = a, n = 2 } in "
                "let c = PairMaybe { m = Maybe::Just { value = Arc::new(30) }, n = 3 } in "
                "let d: Option<Cont<Int32>> = Option::None in "
                "show(OptOps::touch(a, b, c, d))",
                nullable_decls,
            )
        )
        touch_fn = next(f for f in nullable_prog.functions if f.name.endswith(".touch"))
        p_layouts = [touch_fn.locals[pid].layout for pid in touch_fn.param_locals]
        # `Option<Arc<Int64>>` is 8-byte scalar ptr with null_tag=0.
        self.assertEqual(
            (p_layouts[0].size, p_layouts[0].align, p_layouts[0].scalar), (8, 8, "ptr")
        )
        self.assertEqual(p_layouts[0].nullable_null_tag, 0)
        # `{ opt: Option<Arc<Int64>>, n: Int64 }` is 16 bytes (not 24!).
        self.assertEqual((p_layouts[1].size, p_layouts[1].align), (16, 8))
        # `{ m: Maybe, n: Int64 }` is 16 bytes (non-empty-first enum also 8 bytes!).
        self.assertEqual((p_layouts[2].size, p_layouts[2].align), (16, 8))
        # `Option<Cont<Int32>>` is 8-byte scalar ptr.
        self.assertEqual(
            (p_layouts[3].size, p_layouts[3].align, p_layouts[3].scalar), (8, 8, "ptr")
        )
        self.assertEqual(
            run(
                main_program(
                    "let a: Option<Arc<Int64>> = Option::Some { value = Arc::new(10) } in "
                    "let b = PairOpt { opt = a, n = 2 } in "
                    "let c = PairMaybe { m = Maybe::Just { value = Arc::new(30) }, n = 3 } in "
                    "let d: Option<Cont<Int32>> = Option::None in "
                    "let e: Option<Arc<Int64>> = Option::None in "
                    "let f = PairOpt { opt = e, n = 1 } in "
                    "let g = PairMaybe { m = Maybe::Empty, n = 4 } in "
                    "show(OptOps::touch(a, b, c, d) + OptOps::touch(e, f, g, d))",
                    nullable_decls,
                )
            ),
            "60\n",
        )

        # 2. Static immortal `ConstArc`, `TakeArc` in-place reuse (unique & shared),
        #    and O(1)-stack box-last-field TRMC (`lmap`, `lfilter`, `lappend`, mutual TRMC) at `-O0`.
        trmc_decls = textwrap.dedent("""\
            enum List
              | Nil
              | Cons { head: Int64, tail: Arc<List> }

            enum Tree
              | Leaf { v: Int64 }
              | Node { left: Arc<Tree>, right: Arc<Tree> }

            struct Ops
              def build(n: Int64, acc: Arc<List>) -> Arc<List> =
                if n <= 0 then acc
                else Ops::build(n - 1, Arc::new(List::Cons { head = n, tail = acc }))

              def lmap(xs: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> Arc::new(List::Nil)
                  | List::Cons { head, tail } ->
                    Arc::new(List::Cons { head = head + 1, tail = Ops::lmap(tail) })

              def lfilter(xs: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> Arc::new(List::Nil)
                  | List::Cons { head, tail } ->
                    if head % 2 == 0 then
                      Arc::new(List::Cons { head = head, tail = Ops::lfilter(tail) })
                    else
                      Ops::lfilter(tail)

              def lappend(xs: Arc<List>, ys: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> ys
                  | List::Cons { head, tail } ->
                    Arc::new(List::Cons { head = head, tail = Ops::lappend(tail, ys) })

              def even_map(xs: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> Arc::new(List::Nil)
                  | List::Cons { head, tail } ->
                    Arc::new(List::Cons { head = head + 1, tail = Ops::odd_map(tail) })

              def odd_map(xs: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> Arc::new(List::Nil)
                  | List::Cons { head, tail } ->
                    Arc::new(List::Cons { head = head + 2, tail = Ops::even_map(tail) })

              def lsum(xs: Arc<List>, acc: Int64) -> Int64 =
                match xs.get() with
                  | List::Nil -> acc
                  | List::Cons { head, tail } -> Ops::lsum(tail, acc + head)

              def inc_tree(t: Arc<Tree>) -> Arc<Tree> =
                match t.get() with
                  | Tree::Leaf { v } -> Arc::new(Tree::Leaf { v = v + 1 })
                  | Tree::Node { left, right } ->
                    Arc::new(Tree::Node { left = Ops::inc_tree(left), right = Ops::inc_tree(right) })

              def sum_tree(t: Arc<Tree>) -> Int64 =
                match t.get() with
                  | Tree::Leaf { v } -> v
                  | Tree::Node { left, right } -> Ops::sum_tree(left) + Ops::sum_tree(right)
            """)
        trmc_body = textwrap.dedent("""\
            let nil = Arc::new(List::Nil) in
            let _ = nil.get() in
            let xs = Ops::build(1000000, nil) in
            let mapped = Ops::lmap(xs) in
            let filtered = Ops::lfilter(mapped) in
            let s1 = Ops::lsum(filtered, 0) in
            let a = Ops::build(250000, Arc::new(List::Nil)) in
            let b = Ops::build(250000, Arc::new(List::Nil)) in
            let s2 = Ops::lsum(Ops::even_map(Ops::lappend(a, b)), 0) in
            let sh = Ops::build(10, Arc::new(List::Nil)) in
            let sh2 = Ops::lmap(sh) in
            let s3 = Ops::lsum(sh, 0) + Ops::lsum(sh2, 0) in
            let t = Arc::new(Tree::Node {
              left = Arc::new(Tree::Leaf { v = 3 }),
              right = Arc::new(Tree::Leaf { v = 4 }),
            }) in
            let t_shared = Ops::inc_tree(t) in
            let t_uniq = Ops::inc_tree(t_shared) in
            let s4 = Ops::sum_tree(t) + Ops::sum_tree(t_uniq) in
            Print::print(fmt("{} {} {} {}\\n", s1, s2, s3, s4))
            """)
        trmc_prog = compile_text(main_program(trmc_body, trmc_decls))
        by_name = {f.name: f for f in trmc_prog.functions}
        # Immortal `ConstArc` emitted for `Arc::new(List::Nil)`.
        self.assertTrue(
            any(
                isinstance(s, mir.ConstArc)
                for s in perceus.iter_stmts(by_name["main.Main.main"].body)
            )
        )
        # TRMC `$into` variants generated with `WriteArcHole(..., reuse=...)` + `TailCall`.
        for fn_name in (
            "main.Ops.lmap$into",
            "main.Ops.lfilter$into",
            "main.Ops.lappend$into",
            "main.Ops.even_map$into",
            "main.Ops.odd_map$into",
        ):
            self.assertIn(fn_name, by_name)
            stmts = perceus.iter_stmts(by_name[fn_name].body)
            self.assertTrue(any(isinstance(s, mir.TakeArc) for s in stmts))
            self.assertTrue(
                any(
                    isinstance(s, mir.WriteArcHole) and s.reuse is not None
                    for s in stmts
                )
            )
            self.assertTrue(any(isinstance(s, mir.TailCall) for s in stmts))
        # `inc_tree` also TRMC-specializes its right spine (`inc_tree$into`), reusing
        # `TakeArc` tokens via BOTH `AllocArc(reuse=...)` (Leaf) and `WriteArcHole(reuse=...)` (Node)!
        inc_stmts = perceus.iter_stmts(by_name["main.Ops.inc_tree$into"].body)
        self.assertTrue(any(isinstance(s, mir.TakeArc) for s in inc_stmts))
        self.assertTrue(
            any(isinstance(s, mir.AllocArc) and s.reuse is not None for s in inc_stmts)
        )
        self.assertTrue(
            any(
                isinstance(s, mir.WriteArcHole) and s.reuse is not None
                for s in inc_stmts
            )
        )
        # `lmap` keeps `xs` owned (for reuse) and `lsum` keeps `xs` owned (for TCO).
        self.assertEqual(by_name["main.Ops.lmap"].borrowed_params, ())
        self.assertEqual(by_name["main.Ops.lsum"].borrowed_params, ())
        # Expected:
        # s1: evens in 2..1000001 = 2+4+...+1000000 = 500000 * 500001 = 250000500000
        # s2: two copies of 1..250000 = 2 * 31250125000 = 62500250000, plus 250000*(1+2) = 750000 -> 62501000000
        # s3: 55 + 65 = 120
        # s4: (3+4) + (5+6) = 18
        self.assertEqual(
            run(main_program(trmc_body, trmc_decls)),
            "250000500000 62501000000 120 18\n",
        )

        # 3. TCO-preserving borrowed parameters: zero `Dup` at call sites & `TailCall` preserved,
        #    plus mixed borrowed + owned same-variable call.
        borrow_decls = textwrap.dedent("""\
            struct ReadOps
              def sum_at(s: Span<Int64>, i: USize, acc: Int64) -> Int64 =
                if i >= s.len() then acc
                else ReadOps::sum_at(s, i + 1, acc + s[i])

              def mix(borrowed: Span<Int64>, owned: Span<Int64>) -> Int64 =
                let updated = owned.set(0, 99) in
                borrowed[0] + updated[0]
            """)
        borrow_body = (
            "let arr: [4]Int64 = [1, 2, 3, 4] in "
            "let s = arr.span() in "
            "let r = ReadOps::sum_at(s, 0, 0) + ReadOps::sum_at(s, 0, 0) in "
            "let m = ReadOps::mix(s, s) in "
            "show(r + m)"
        )
        borrow_prog = compile_text(main_program(borrow_body, borrow_decls))
        b_fns = {f.name: f for f in borrow_prog.functions}
        sum_fn = b_fns["main.ReadOps.sum_at"]
        mix_fn = b_fns["main.ReadOps.mix"]
        self.assertEqual(sum_fn.borrowed_params, (sum_fn.param_locals[0],))
        self.assertTrue(
            any(isinstance(s, mir.TailCall) for s in perceus.iter_stmts(sum_fn.body))
        )
        self.assertEqual(mix_fn.borrowed_params, (mix_fn.param_locals[0],))
        # Calling `sum_at(s, ...)` twice requires zero `Dup`s; only `mix(s, s)` needs 1 `Dup`.
        main_dups = [
            s
            for s in perceus.iter_stmts(b_fns["main.Main.main"].body)
            if isinstance(s, mir.Dup)
        ]
        self.assertEqual(len(main_dups), 1)
        self.assertEqual(run(main_program(borrow_body, borrow_decls)), "120\n")

    @unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
    def test_perceus_fuzzer(self) -> None:
        from tests import fuzz

        for seed in (1, 2, 3, 4):
            with self.subTest(seed=seed):
                declarations, body, expected = fuzz.program(seed, 25)
                self.assertEqual(run(main_program(body, declarations)), expected)


#
# Test helpers
#


def execute(program: mir.Program) -> str:
    assert CLANG is not None
    main_fn = next(f for f in program.functions if f.export == "main")
    match main_fn.result_scalar:
        case "i32":
            body = 'int32_t out = (int32_t)volute_main();\n    printf("%" PRId32 "\\n", out);'
        case "i64" | "ptr":
            body = 'int64_t out = (int64_t)volute_main();\n    printf("%" PRId64 "\\n", out);'
        case "f32" | "f64":
            body = 'double out = (double)volute_main();\n    printf("%.17g\\n", out);'
        case None:
            body = "volute_main();"
    with tempfile.TemporaryDirectory() as directory:
        unit = llvm.emit(program)
        ll_source = Path(directory) / "input.ll"
        ffi_source = Path(directory) / "input_ffi.c"
        h_source = Path(directory) / "input.h"
        ll_source.write_text(unit.ir, encoding="utf-8")
        ffi_source.write_text(unit.ffi, encoding="utf-8")
        h_source.write_text(unit.header, encoding="utf-8")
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
                CLANG,
                f"--target={program.config.triple}",
                "-DVOLUTE_NO_MAIN",
                f"-I{directory}",
                f"-I{rt}",
                str(ll_source),
                str(ffi_source),
                str(rt / "volute_runtime.c"),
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


def run_program(program: mir.Program) -> tuple[str, str]:
    """Compile a lowered program to a native binary, run it, and answer `(stdout, stderr)`."""
    with tempfile.TemporaryDirectory() as directory:
        entry_bin = dist.build(program, Path(directory) / "main")
        result = subprocess.run(
            (str(entry_bin),), capture_output=True, text=True, check=True
        )
        return result.stdout, result.stderr


def run_both(
    text: str, config: vocab.BuildConfig = vocab.DEFAULT_CONFIG
) -> tuple[str, str]:
    """Compile a program to a native binary, run it, and answer `(stdout, stderr)`."""
    return run_program(compile_text(text, config))


def run(text: str, config: vocab.BuildConfig = vocab.DEFAULT_CONFIG) -> str:
    """Compile a program to a native binary, run it, and assert zero leaks."""
    stdout, stderr = run_both(text, config)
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


def elaborate_text(
    text: str, config: vocab.BuildConfig = vocab.DEFAULT_CONFIG
) -> tir.Program:
    parsed = parser.Parser().program_from_file("main", parse(text))
    return tir.elaborate(parsed, "Main", config)


def compile_text(
    text: str, config: vocab.BuildConfig = vocab.DEFAULT_CONFIG
) -> mir.Program:
    return perceus.apply(mir.lower(elaborate_text(text, config)))


def load_program(files: dict[str, str], entry: str = "app/main.volute") -> mir.Program:
    """Write the files to a workspace (`src/` + entry), then lower to MIR."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(textwrap.dedent(text))
        parsed = parser.Parser().parse_program(root / entry, root / "src")
        return perceus.apply(mir.lower(tir.elaborate(parsed, "Main")))


def parse(text: str) -> ast.File:
    return parser.Parser().parse(source.File(Path("backend.volute"), text))


if __name__ == "__main__":
    unittest.main()
