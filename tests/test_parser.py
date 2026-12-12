import dataclasses
import subprocess
import sys
import tempfile
import textwrap
import unittest
from hashlib import sha256
from pathlib import Path

import tree_sitter
import tree_sitter_volute

from volute import ast, source
from volute.excepts import UserError
from volute.parser import Parser

__all__ = ["ParserTests"]


#
# Tests
#


class ParserTests(unittest.TestCase):
    def test_parser_reuses_instance_and_keeps_sources_separate(self) -> None:
        reusable = Parser()
        engine = reusable.tree_sitter_parser
        first_source = source.File(Path("first.volute"), "struct First")
        second_source = source.File(Path("second.volute"), "struct Second")
        first = reusable.parse(first_source)
        with self.assertRaises(UserError) as raised:
            reusable.parse(
                source.File(
                    Path("broken.volute"),
                    "struct A impl A = def f() = [",
                )
            )
        second = reusable.parse(second_source)
        self.assertIs(reusable.tree_sitter_parser, engine)
        self.assertIs(first.loc.source, first_source)
        self.assertIs(second.loc.source, second_source)
        self.assertEqual(expect(first.definitions[0], ast.Struct).name, "First")
        self.assertEqual(expect(second.definitions[0], ast.Struct).name, "Second")
        self.assertEqual(raised.exception.loc.source.path, Path("broken.volute"))
        self.assertEqual(raised.exception.id, "invalid-syntax")

    def test_bare_fields_and_definition_boundaries(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            # File header

            # First struct
            struct A {
              # Field
              value: Int32,
              other: Text,
            }
            # Its methods
            impl A =
            # Method
            def f() = 1
            # Second struct
            struct B
            """)
        )
        a, impl, b = file.definitions
        a, b = expect(a, ast.Struct), expect(b, ast.Struct)
        self.assertEqual(a.name, "A")
        self.assertEqual(b.name, "B")
        self.assertEqual(len(a.fields), 2)
        self.assertEqual(len(expect(impl, ast.Impl).defs), 1)
        with self.assertRaises(UserError):
            parse_text("struct A impl A = def f() = 1 late: Int32")

    def test_literal_values_fmt_and_include_str(self) -> None:
        node = expression(
            '[001, -7, 2.5e2, -1.5, true, false, "é\\n", ()]', ast.ArrayExpr
        )
        items = node.elements
        self.assertEqual(expect(items[0], ast.LiteralExpr).value, 1)
        self.assertEqual(expect(items[1], ast.LiteralExpr).value, -7)
        self.assertEqual(expect(items[2], ast.LiteralExpr).value, 250.0)
        self.assertEqual(expect(items[3], ast.LiteralExpr).value, -1.5)
        self.assertIs(expect(items[4], ast.LiteralExpr).value, True)
        self.assertIs(expect(items[5], ast.LiteralExpr).value, False)
        self.assertIsNone(expect(items[7], ast.LiteralExpr).value)
        literal = expect(items[6], ast.LiteralExpr)
        self.assertEqual(literal.value, "é\n")
        data = node.loc.source.text.encode()
        self.assertEqual(
            data[literal.loc.span.beg.offset : literal.loc.span.end.offset],
            b'"\xc3\xa9\\n"',
        )
        self.assertIs(literal.loc.source, node.loc.source)
        self.assertEqual(literal.loc.span.beg.column, literal.loc.span.beg.offset)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mutate(literal, "value", "changed")
        # `fmt(...)` desugars directly to `Display::display` and `Text::concat`.
        format_ = expression(
            r'fmt("{{a}} {}\n{}", x, y.z(),)', ast.StaticMethodCallExpr
        )
        self.assertEqual(expect(format_.receiver, ast.IdType).name, "Text")
        self.assertEqual(format_.method, "concat")
        left_concat = expect(format_.arguments[0], ast.StaticMethodCallExpr)
        self.assertEqual(expect(left_concat.arguments[1], ast.LiteralExpr).value, "\n")
        inner_concat = expect(left_concat.arguments[0], ast.StaticMethodCallExpr)
        self.assertEqual(
            expect(inner_concat.arguments[0], ast.LiteralExpr).value, "{a} "
        )
        # `include_str` parses cleanly into `IncludeStrExpr` without touching disk during parse.
        inc = expression('include_str("shaders/tri.wgsl")', ast.IncludeStrExpr)
        self.assertEqual(inc.path, "shaders/tri.wgsl")
        for bad in ("include_str()", "include_str(x)", 'include_str("a", "b")'):
            with self.subTest(bad=bad), self.assertRaises(UserError):
                parse_text(f"impl A = def f() = {bad}")
        escaped = expression(r'"\n\r\t\0\\\"\u{e9}\u{1F41A}"', ast.LiteralExpr)
        self.assertEqual(escaped.value, '\n\r\t\0\\"é🐚')

    def test_types_and_declarations(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct A {
              x: [3]Text,
            }
            for<T: I + J>
            impl Pair<T, A>: J =
            def f(
              arg: UInt32,
            ) -> Bool = true
            trait I = def f(self, x: Float64) -> Unit
            """)
        )
        struct = expect(file.definitions[0], ast.Struct)
        impl = expect(file.definitions[1], ast.Impl)
        trait = expect(file.definitions[2], ast.Trait)
        array = expect(struct.fields[0].type, ast.ArrayType)
        self.assertEqual(expect(array.length, ast.LiteralExpr).value, 3)
        self.assertEqual(expect(array.element, ast.IdType).name, "Text")
        self.assertEqual(expect(impl.trait, ast.IdType).name, "J")
        self.assertEqual(expect(impl.type, ast.IdType).name, "Pair")
        (formal,) = impl.formals
        self.assertEqual(formal.name, "T")
        self.assertEqual(
            [expect(b, ast.IdType).name for b in formal.bounds], ["I", "J"]
        )
        self.assertEqual(
            expect(impl.defs[0].return_type, ast.PrimitiveType).name, "Bool"
        )
        self.assertIsNone(expect(trait.body[0], ast.Def).body)

    def test_value_parameters_and_comptime_type_args(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            derive(PartialEq)
            struct Buf<T, n: USize> { data: [n]T }
              def len(self) noa -> USize = n
            struct Holder { grid: [2 + 3]Buf<Int32, 2 * 2>, tag: Tag<K::count() + 1> }
            """)
        )
        buf = expect(file.definitions[0], ast.Struct)
        self.assertEqual(buf.formals[0].name, "T")
        self.assertIsNone(buf.formals[0].value_type)
        self.assertEqual(buf.formals[1].name, "n")
        self.assertEqual(
            expect(buf.formals[1].value_type, ast.PrimitiveType).name, "USize"
        )
        # Inherent impl and derived PartialEq impl pass value formals as LidExpr without trait bounds.
        inherent = expect(file.definitions[1], ast.Impl)
        self.assertEqual(
            expect(expect(inherent.type, ast.IdType).arguments[1], ast.LidExpr).name,
            "n",
        )
        derived = expect(file.definitions[2], ast.Impl)
        self.assertEqual(len(derived.formals[0].bounds), 1)
        self.assertEqual(derived.formals[1].bounds, ())
        self.assertEqual(
            expect(derived.formals[1].value_type, ast.PrimitiveType).name, "USize"
        )
        self.assertEqual(
            expect(expect(derived.type, ast.IdType).arguments[1], ast.LidExpr).name,
            "n",
        )
        holder = expect(file.definitions[3], ast.Struct)
        grid = expect(holder.fields[0].type, ast.ArrayType)
        self.assertEqual(expect(grid.length, ast.StaticMethodCallExpr).method, "add")
        elem = expect(grid.element, ast.IdType)
        self.assertEqual(expect(elem.arguments[0], ast.PrimitiveType).name, "Int32")
        self.assertEqual(
            expect(elem.arguments[1], ast.StaticMethodCallExpr).method, "mul"
        )
        tag = expect(holder.fields[1].type, ast.IdType)
        self.assertEqual(
            expect(tag.arguments[0], ast.StaticMethodCallExpr).method, "add"
        )

    def test_operator_desugaring_and_grouping(self) -> None:
        node = expression("let x = 1 in 2 + 3 * 4; -x", ast.LetExpr)
        self.assertEqual(expect(node.init, ast.LiteralExpr).value, 1)
        seq = expect(node.body, ast.LetExpr)
        self.assertIsInstance(seq.pattern, ast.WildcardPattern)
        add = expect(seq.init, ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(add.receiver, ast.IdType).name, add.method), ("Add", "add")
        )
        mul = expect(add.arguments[1], ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(mul.receiver, ast.IdType).name, mul.method), ("Mul", "mul")
        )
        neg = expect(seq.body, ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(neg.receiver, ast.IdType).name, neg.method), ("Neg", "neg")
        )
        # Unary `+` and unary `^` were removed.
        for bad in ("+1", "+x", "^self", "^p"):
            with self.subTest(bad=bad), self.assertRaises(UserError):
                parse_text(f"impl A = def f() = {bad}")

    def test_condition_and_boolean_desugaring(self) -> None:
        node = expression("if x then x.run() else if true then 1 else 2", ast.LetExpr)
        self.assertIsInstance(node.init, ast.LidExpr)
        outer = expect(node.body, ast.MatchExpr)
        self.assertEqual(len(outer.arms), 2)
        inner = expect(outer.arms[1].body, ast.LetExpr)
        self.assertIs(expect(inner.init, ast.LiteralExpr).value, True)
        with self.assertRaises(UserError):
            parse_text("impl A = def f() = if x: T = value then 1 else 2")

    def test_calls_indices_and_turbofish(self) -> None:
        node = expression(
            textwrap.dedent("""\
            Factory::make(
              T {
                v=1,
              },
              [
                1,
                2,
              ],
            ).items[0]
            """),
            ast.IndexExpr,
        )
        call = expect(
            expect(node.receiver, ast.DotExpr).receiver, ast.StaticMethodCallExpr
        )
        self.assertEqual(expect(call.receiver, ast.IdType).name, "Factory")
        constructor = expect(call.arguments[0], ast.StructExpr)
        array = expect(call.arguments[1], ast.ArrayExpr)
        self.assertEqual(constructor.type.name, "T")
        self.assertEqual(len(array.elements), 2)
        # Static calls accept both `Type::f<T>()` and `Type::f::<T>()`.
        turbo = expression("Factory::make::<Int32>(1)", ast.StaticMethodCallExpr)
        plain = expression("Factory::make<Int32>(1)", ast.StaticMethodCallExpr)
        self.assertEqual(
            expect(turbo.type_arguments[0], ast.PrimitiveType).name,
            expect(plain.type_arguments[0], ast.PrimitiveType).name,
        )

    def test_polymorphic_declarations_and_nested_arguments(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct Box<T,> { value: T }
            for<T>
            impl Box<T> =
            def convert<U,>(
              x: U,
            ) -> Box<U> = Box<U> {
              value=x,
            }
            impl Main = def main() = Factory::make<
              Box<Box<Int32>>,
            >(
              Box {value=1},
            )
            """)
        )
        box = expect(file.definitions[0], ast.Struct)
        impl = expect(file.definitions[1], ast.Impl)
        main = expect(file.definitions[2], ast.Impl)
        self.assertEqual([f.name for f in box.formals], ["T"])
        self.assertEqual(box.formals[0].bounds, ())
        method = impl.defs[0]
        self.assertEqual([f.name for f in method.formals], ["U"])
        self.assertIsInstance(method.body, ast.StructExpr)
        call = expect(main.defs[0].body, ast.StaticMethodCallExpr)
        outer = expect(call.type_arguments[0], ast.IdType)
        inner = expect(outer.arguments[0], ast.IdType)
        self.assertEqual(expect(inner.arguments[0], ast.PrimitiveType).name, "Int32")
        generic_recv = expression("Span<Int32>::name()", ast.StaticMethodCallExpr)
        self.assertEqual(expect(generic_recv.receiver, ast.IdType).name, "Span")
        self.assertEqual(
            expect(
                expect(generic_recv.receiver, ast.IdType).arguments[0],
                ast.PrimitiveType,
            ).name,
            "Int32",
        )
        self.assertEqual(generic_recv.method, "name")

    def test_generic_parameter_suffixes(self) -> None:
        file = parse_text(
            "struct Pair<T, U> for<T, U> impl Pair<T, U> = def choose<V>(self, value: V) = value"
        )
        pair = expect(file.definitions[0], ast.Struct)
        self.assertEqual([f.name for f in pair.formals], ["T", "U"])
        method = expect(file.definitions[1], ast.Impl).defs[0]
        self.assertEqual([f.name for f in method.formals], ["V"])
        self.assertTrue(method.has_self)
        for text in (
            "for T struct Box",
            "for (T) struct Box",
            "for <T> struct Box",
            "struct Box for T impl Box = def get(self) = self",
            "struct Box<>",
            "struct Box impl Box = def get<>(self) = self",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(text)

    def test_self_parameter_and_formal_convention(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct Box<T> { value: T }
            for<T>
            impl Box<T> =
              def get(
                self,
              ) = self.value
              def make(
                x: T,
              ) = x
            """)
        )
        expect(file.definitions[0], ast.Struct)
        instance, static = expect(file.definitions[1], ast.Impl).defs
        self.assertTrue(instance.has_self)
        self.assertEqual(instance.params, ())
        self.assertFalse(static.has_self)
        self.assertEqual(len(static.params), 1)
        for text in (
            "module M =",
            "struct A impl A = def f() = A.x",
            "struct A impl A = def f() = A::x",
            "struct A impl A = def f() = A.g()",
            "struct A impl A = def f(x, self) = x",
            "struct A impl A = def f(self: A) = self",
            "struct A impl A = def f(self, self) = self",
            "struct A impl A = def f() = let self = 1 in self",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(text)

    def test_parser_uses_text_without_reading_path(self) -> None:
        file = source.File(Path("/nonexistent/volute-input.volute"), "struct A")
        parsed = parser.parse(file)
        self.assertIs(parsed.loc.source, file)
        self.assertEqual(expect(parsed.definitions[0], ast.Struct).name, "A")

    def test_conversions_and_let_annotations(self) -> None:
        node = expression("let x: Int64 = Int64(1) in Float32(x)", ast.LetExpr)
        self.assertEqual(expect(node.pattern, ast.BindPattern).name, "x")
        self.assertEqual(expect(node.type, ast.PrimitiveType).name, "Int64")
        conversion = expect(node.init, ast.ConversionExpr)
        self.assertEqual(conversion.type.name, "Int64")
        self.assertEqual(expect(node.body, ast.ConversionExpr).type.name, "Float32")
        self.assertIsNone(expression("let x = 1 in x", ast.LetExpr).type)

    def test_enums_inline_defs_and_matches(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            enum List<T>
              | Empty
              | Cons { head: T, tail: List<T> }
              def is_empty(self) noa -> Bool =
                match self with
                  | List::Empty -> true
                  | _ -> false
            struct A
              def f() = match List::Empty with
                | List::Cons { head = -1, tail } -> (1 | 2)
                | Point { x, y = () } -> x
                | other -> List<Int32>::Cons { head = 1, tail = List::Empty }
            """)
        )
        # Inline defs desugar into a dedicated `ast.Impl` right after each data declaration.
        list_, list_impl, struct_a, a_impl = file.definitions
        list_ = expect(list_, ast.Enum)
        self.assertEqual([c.name for c in list_.cases], ["Empty", "Cons"])
        self.assertEqual(list_.cases[0].fields, ())
        self.assertEqual([f.name for f in list_.cases[1].fields], ["head", "tail"])
        list_impl = expect(list_impl, ast.Impl)
        self.assertEqual(len(list_impl.defs), 1)
        self.assertTrue(list_impl.defs[0].noa)
        expect(struct_a, ast.Struct)
        body = expect(expect(a_impl, ast.Impl).defs[0].body, ast.MatchExpr)
        self.assertIsInstance(body.value, ast.EnumExpr)
        first, second, third = body.arms
        cons = expect(first.pattern, ast.EnumPattern)
        self.assertEqual((cons.type, cons.case), ("List", "Cons"))
        head, tail = cons.fields
        self.assertEqual((head.name, tail.name), ("head", "tail"))
        self.assertEqual(expect(head.pattern, ast.LiteralPattern).value, -1)
        # Field shorthand `{ tail }` desugars to `FieldPattern("tail", BindPattern("tail"))`.
        self.assertEqual(expect(tail.pattern, ast.BindPattern).name, "tail")
        inner = expect(first.body, ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(inner.receiver, ast.IdType).name, inner.method), ("BitOr", "bit_or")
        )
        point = expect(second.pattern, ast.StructPattern)
        self.assertEqual(expect(point.fields[0].pattern, ast.BindPattern).name, "x")
        self.assertIsNone(expect(point.fields[1].pattern, ast.LiteralPattern).value)
        self.assertEqual(expect(third.pattern, ast.BindPattern).name, "other")
        made = expect(third.body, ast.EnumExpr)
        self.assertEqual(
            (made.case, [f.name for f in made.fields]), ("Cons", ["head", "tail"])
        )
        for text in (
            "enum E = A(Int32)",
            "enum E = A {}",
            "enum E | A struct S impl S = def f() = E::A(1)",
            "enum E | A struct S impl S = def f() = E::A {}",
            "enum E | A struct S impl S = def f(e: E) = match e with | E::A(x) -> ()",
            "enum E | A struct S impl S = def f() = E.A",
            "enum E | A struct S impl S = def f(e: E) = match e with | E.A -> ()",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(text)

    def test_match_arm_option_a_grammar(self) -> None:
        # Match arms accept `let`, `if`, `;`, and expressions up to `^` directly
        # (including `;` followed by `if` and `match` inside a `let` init);
        # `|`, comparisons, and bare/trailing nested `match` require parentheses.
        node = expression(
            "match x with | 1 -> if c then 2 else 3 | 2 -> let y = 4 in y "
            "| 3 -> a.f(); b.g() | 4 -> a ^ b & c "
            "| 5 -> a.f(); if c then 2 else 3 "
            "| 6 -> let y = match z with | 2 -> 3 | _ -> 4 in y | _ -> 6",
            ast.MatchExpr,
        )
        self.assertEqual(len(node.arms), 7)
        self.assertIsInstance(node.arms[0].body, ast.LetExpr)
        self.assertIsInstance(node.arms[1].body, ast.LetExpr)
        self.assertIsInstance(node.arms[2].body, ast.LetExpr)
        xor = expect(node.arms[3].body, ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(xor.receiver, ast.IdType).name, xor.method), ("BitXor", "bit_xor")
        )
        self.assertIsInstance(node.arms[4].body, ast.LetExpr)
        self.assertIsInstance(node.arms[5].body, ast.LetExpr)
        self.assertIsInstance(node.arms[6].pattern, ast.WildcardPattern)
        # Outside an arm, `|` is bitwise or.
        bitor = expression("1 + 2 | 3", ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(bitor.receiver, ast.IdType).name, bitor.method), ("BitOr", "bit_or")
        )
        # Bare `|`, `==`, and nested `match` at a match arm's right edge require parentheses.
        for bad in (
            "match x with | 1 -> 2 | 3",
            "match x with | 1 -> a == b | _ -> false",
            "match x with | 1 -> match y with | 2 -> 3 | _ -> 0",
            "match x with | 1 -> let y = 2 in match z with | 3 -> 4 | _ -> 5 | _ -> 0",
            "match x with | 1 -> a.f(); match y with | 2 -> 3 | _ -> 4 | _ -> 0",
        ):
            with self.subTest(bad=bad), self.assertRaises(UserError):
                parse_text(f"impl A = def f() = {bad}")

    def test_precedence_is_the_shape_of_the_grammar(self) -> None:
        # `&`, `^`, and `|` bind tighter than comparisons, with `&` > `^` > `|`.
        or_eq = expression("a | b == c", ast.StaticMethodCallExpr)
        self.assertEqual(
            (expect(or_eq.receiver, ast.IdType).name, or_eq.method), ("PartialEq", "eq")
        )
        self.assertEqual(
            expect(or_eq.arguments[0], ast.StaticMethodCallExpr).method, "bit_or"
        )
        xor_or = expression("a ^ b | c", ast.StaticMethodCallExpr)
        self.assertEqual(xor_or.method, "bit_or")
        self.assertEqual(
            expect(xor_or.arguments[0], ast.StaticMethodCallExpr).method, "bit_xor"
        )
        left = expect(
            expression("a - b - c", ast.StaticMethodCallExpr).arguments[0],
            ast.StaticMethodCallExpr,
        )
        self.assertEqual(left.method, "sub")
        # An open form is never an operator's operand without parentheses.
        self.assertIsInstance(
            expression("a + (if c then x else y)", ast.StaticMethodCallExpr).arguments[
                1
            ],
            ast.LetExpr,
        )
        for bad in ("a + if c then x else y", "a + let x = 1 in x"):
            with self.subTest(bad=bad), self.assertRaises(UserError):
                parse_text(f"impl A = def f() = {bad}")

    def test_let_and_sequence_nesting(self) -> None:
        node = expression("let x = 1 in a.f(x); x", ast.LetExpr)
        rest = expect(node.body, ast.LetExpr)
        self.assertIsInstance(rest.init, ast.MethodCallExpr)
        self.assertIsInstance(rest.body, ast.LidExpr)
        # `let ... in` and `;` compose directly inside `if`, calls, and `let` initializers.
        branch = (
            expect(
                expression("if c then let y = 1 in y else 2", ast.LetExpr).body,
                ast.MatchExpr,
            )
            .arms[0]
            .body
        )
        self.assertIsInstance(branch, ast.LetExpr)
        self.assertIsInstance(
            expression("a.f(let y = 1 in y)", ast.MethodCallExpr).arguments[0],
            ast.LetExpr,
        )
        self.assertIsInstance(
            expression("let x = let y = 1 in y in x", ast.LetExpr).init,
            ast.LetExpr,
        )
        self.assertIsInstance(
            expression("if c then a.f(); b.g() else z", ast.LetExpr).body,
            ast.MatchExpr,
        )
        for text in (
            "var y = 1; y",
            "x; y;",
            "let x = 1; x",
            "let x = 1",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(f"impl A = def f() = {text}")

    def test_deleted_mutable_and_pointer_syntax_is_rejected(self) -> None:
        for text in (
            "impl A = def f() = n = 1",
            "impl A = def f() = while c do (1)",
            "impl A = def f() = loop (break)",
            "impl A = def f() = &x",
            "impl A = def f() = *x",
            "impl A = def f() = var x = 1; x",
            "struct S { p: &Int32 }",
            "struct S { p: ^Int32 }",
            "struct S { p: *Int32 }",
            "struct S { s: []Int32 }",
            "impl A = def f(&self) = self",
            "impl A = def f(*self) = self",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(text)

    def test_derive_desugars_to_impls(self) -> None:
        _, struct, peq, eq = parse_text(
            "impl A = def f() = x derive(PartialEq, Eq) struct S { x: Int32 }"
        ).definitions
        self.assertEqual(expect(struct, ast.Struct).name, "S")
        self.assertEqual(
            expect(expect(peq, ast.Impl).trait, ast.IdType).name, "PartialEq"
        )
        self.assertEqual(expect(peq, ast.Impl).defs[0].name, "eq")
        self.assertEqual(expect(expect(eq, ast.Impl).trait, ast.IdType).name, "Eq")
        self.assertEqual(expect(eq, ast.Impl).defs, ())

    def test_zed_highlights_name_what_the_grammar_has(self) -> None:
        root = Path(__file__).resolve().parents[1]
        text = (root / "editors/zed/languages/volute/highlights.scm").read_text()
        language = tree_sitter.Language(tree_sitter_volute.language())
        query = tree_sitter.Query(language, text)
        tree = tree_sitter.Parser(language).parse(
            b'struct A impl A = def f(n: Int32) -> Never = # spin\n (let s = include_str("a.wgsl") in A::f(n + 1))'
        )
        captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
        spelled = {
            name: {(n.text or b"").decode() for n in nodes}
            for name, nodes in captures.items()
        }
        self.assertLessEqual(
            {"impl", "def", "include_str", "let", "in"}, spelled["keyword"]
        )
        self.assertLessEqual({"=", "+"}, spelled["operator"])
        self.assertEqual(spelled["comment"], {"# spin"})
        self.assertLessEqual({"Int32", "Never"}, spelled["type.builtin"])

    def test_trait_members_and_empty_forms(self) -> None:
        file = parse_text("trait I = def f(self) -> Int32 def g(self, x: Int32) = x")
        trait = expect(file.definitions[0], ast.Trait)
        abstract, concrete = trait.body
        self.assertTrue(abstract.has_self)
        self.assertIsNone(abstract.body)
        self.assertIsNotNone(concrete.body)
        self.assertEqual(parse_text("").definitions, ())
        self.assertEqual(expression("[]", ast.ArrayExpr).elements, ())
        self.assertIsNone(expression("()", ast.LiteralExpr).value)
        file = parse_text("export { A } import { m { B } } struct A")
        self.assertIsNotNone(file.export)
        self.assertEqual(len(file.imports), 1)
        self.assertIsNone(parse_text("import { m { B } }").export)
        self.assertEqual(parse_text("export {} import {}").imports, ())
        with self.assertRaises(UserError):
            parse_text("import { m { B } } export { A }")
        file = parse_text("struct Marker trait Tag impl Marker: Tag impl Marker")
        marker, tag, with_trait, own = file.definitions
        self.assertEqual(expect(marker, ast.Struct).fields, ())
        self.assertEqual(expect(tag, ast.Trait).body, ())
        self.assertEqual(expect(with_trait, ast.Impl).defs, ())
        self.assertIsNone(expect(own, ast.Impl).trait)
        for text in (
            "struct Marker {}",
            "trait Tag =",
            "struct A impl A =",
            "trait T struct A impl A: T =",
        ):
            with self.subTest(text=text), self.assertRaises(UserError):
                parse_text(text)

    def test_invalid_syntax_has_location(self) -> None:
        for text in [
            "struct A impl A = def f() = let mut x = 1 in x",
            "struct A impl A = def f() = x := 1",
            "struct A impl A = def f() = T(1)",
            "struct A impl A = def f() = [1,,]",
            "struct A impl A = def f() = if true then 1",
            "struct A impl A = def f(x) = x",
            "struct A { x }",
            "struct A extends B =",
            "struct A impl A = def f(self) -> Int32",
            "trait I = x: Int32",
            "struct A { def f() = 1 }",
            "struct A with I =",
            "impl A: =",
            "impl<T> A<T> =",
            "struct A impl A = def f() = Array(1)",
            "struct A impl A = def f() = { a = 1 }",
            "struct A { r: { a: Int32 } }",
        ]:
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                parse_text(text)
            self.assertEqual(raised.exception.loc.source.path, Path("test.volute"))
            self.assertEqual(raised.exception.id, "invalid-syntax")
        places = {
            "struct A\nimpl A =\n  def f() =\n    let x = 1\n    A::g(x)\n": (
                4,
                "invalid syntax",
            ),
            "struct A\nimpl A =\n  def f() =\n    if true || false then 1 else 2": (
                4,
                "unexpected |",
            ),
            "struct A\nimpl A =\n  def f() = A::g(1": (
                3,
                "expected )",
            ),
        }
        for text, (line, message) in places.items():
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                parse_text(text)
            self.assertEqual(raised.exception.loc.span.beg.line + 1, line)
            self.assertEqual(raised.exception.message, message)

    def test_file_reading_preserves_crlf_and_supplied_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.volute"
            path.write_bytes(b"impl A =\r\ndef f() = 1\r\n")
            file = parser.parse(source.File(path, path.read_bytes().decode("utf-8")))
            value = expect(file.definitions[0], ast.Impl).defs[0].body
            assert value is not None
            self.assertEqual(value.loc.span.beg.line, 1)
            self.assertEqual(value.loc.span.beg.column, 10)
            self.assertEqual(file.loc.source.text.encode(), path.read_bytes())
            self.assertEqual(parser.parse(source.File(path, "")).definitions, ())

    def test_cli_entry_default_and_writes_all_stages(self) -> None:
        path = Path(__file__).resolve().parents[1] / "examples/fibonacci.volute"
        command = [sys.executable, "-m", "volute.cli", "build", str(path)]
        for bad_args in (
            [*command, "Fibonacci"],
            [*command, "--target", "wasm32-unknown-unknown"],
            [*command, "--target", "x86_64--linux"],
            [*command, "--target", "x86_64-linux-windows"],
            [*command, "--arch", "x86_64"],
            [*command, "--emit-c"],
            [*command, "--link", "foo.c"],
            [*command, "--cflag", "-Wall"],
            [*command, "--ldflag", "-lm"],
            [*command, "--emit", "ast"],
            [sys.executable, "-m", "volute.cli", str(path)],
            [*command, "-O9"],
        ):
            res = subprocess.run(bad_args, capture_output=True, text=True)
            self.assertEqual(res.returncode, 2)
        result = subprocess.run(
            [*command, "-O0"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        entry_path = Path(result.stdout.strip())
        self.assertTrue(entry_path.is_file())
        self.assertIn("File(", entry_path.with_name("Main.ast").read_text())
        self.assertIn("volute_run", entry_path.with_name("Main.ll").read_text())
        self.assertIn(
            "volute_runtime.h", entry_path.with_name("Main_ffi.c").read_text()
        )
        self.assertIn("volute_run", entry_path.with_name("Main.h").read_text())

    def test_cli_output_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for parent in ("one", "two"):
                path = root / parent / "example.part.volute"
                path.parent.mkdir()
                path.write_text(
                    "struct Main def main() = () struct Other def main() = ()"
                )
                digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
                for entry, extra in (("Main", ()), ("Other", ("--entry", "Other"))):
                    command = [
                        sys.executable,
                        "-m",
                        "volute.cli",
                        "build",
                        str(path),
                        *extra,
                    ]
                    result = subprocess.run(
                        command, cwd=root, capture_output=True, text=True
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    out_dir = Path("build/volute") / f"example.part-{digest}-{entry}"
                    self.assertEqual(result.stdout.strip(), str(out_dir / entry))
                    for suffix in (".ast", ".ll", "_ffi.c", ".h"):
                        self.assertTrue((root / out_dir / f"{entry}{suffix}").is_file())
                    self.assertTrue((root / out_dir / "build.ninja").is_file())

    def test_cli_resolves_cwd_src(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src/math").mkdir(parents=True)
            (root / "app").mkdir()
            (root / "src/math/add.volute").write_text(
                "export { Adder } struct Adder def one(x: Int32) -> Int32 = x + 1\n"
            )
            (root / "src/math.volute").write_text(
                "export { Adder } import { math.add { Adder } }\n"
            )
            entry = root / "app/math.volute"
            entry.write_text(
                "import { math { Adder } } struct Main def main() -> Int32 = Adder::one(41)\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "volute.cli",
                    "build",
                    "app/math.volute",
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / result.stdout.strip()).is_file())

    def test_example_and_cli(self) -> None:
        path = Path(__file__).resolve().parents[1] / "examples/fibonacci.volute"
        # Three structs (`Main`, `Fibonacci`, `Print`), each with inline defs -> 6 desugared definitions.
        self.assertEqual(
            len(
                parser.parse(
                    source.File(path, path.read_bytes().decode("utf-8"))
                ).definitions
            ),
            6,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "volute.cli",
                "build",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        entry_path = Path(result.stdout.strip())
        self.assertIn("File(", entry_path.with_name("Main.ast").read_text())
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.volute"
            bad.write_text("struct A impl A = def f() = [")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "volute.cli",
                    "build",
                    str(bad),
                    "--entry",
                    "A",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(bad), result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_extern_struct_and_intrinsic_def(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct extern GpuBuffer
              extern def destroy(self) noa from "webgpu__buffer_destroy"
              def noop(self) noa = ()
            struct Plain { x: Int32 }
            struct Panic
              intrinsic def trap() noa -> Never from "trap"
            enum E
              | A
              intrinsic def tag(self) noa -> UInt32 from "tag"
            """)
        )
        gpu_buf, gpu_impl, plain, panic, panic_impl, enum_d, enum_impl = (
            file.definitions
        )
        expect(gpu_buf, ast.ExternStruct)
        self.assertEqual(len(expect(gpu_impl, ast.Impl).defs), 2)
        self.assertFalse(expect(gpu_impl, ast.Impl).defs[0].is_intrinsic)
        expect(plain, ast.Struct)
        self.assertTrue(expect(panic_impl, ast.Impl).defs[0].is_intrinsic)
        self.assertEqual(expect(panic_impl, ast.Impl).defs[0].link_name, "trap")
        self.assertIsNone(expect(panic_impl, ast.Impl).defs[0].body)
        expect(panic, ast.Struct)
        expect(enum_d, ast.Enum)
        self.assertTrue(expect(enum_impl, ast.Impl).defs[0].is_intrinsic)
        self.assertEqual(expect(enum_impl, ast.Impl).defs[0].link_name, "tag")

    def test_parameterized_traits_and_default_type_params(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            trait Convert<To> =
              def convert(self) -> To
            trait Mul<Rhs = Self, Out = Self>: Convert<Out> =
              def mul(self, other: Rhs) -> Out
            struct Pair<A, B = A> { a: A, b: B }
            """)
        )
        conv, mul, pair = file.definitions
        conv_tr = expect(conv, ast.Trait)
        self.assertEqual(tuple(f.name for f in conv_tr.formals), ("To",))
        self.assertIsNone(conv_tr.formals[0].default)

        mul_tr = expect(mul, ast.Trait)
        self.assertEqual(tuple(f.name for f in mul_tr.formals), ("Rhs", "Out"))
        self.assertEqual(expect(mul_tr.formals[0].default, ast.IdType).name, "Self")
        self.assertEqual(expect(mul_tr.formals[1].default, ast.IdType).name, "Self")
        self.assertEqual(expect(mul_tr.supers[0], ast.IdType).name, "Convert")

        pair_data = expect(pair, ast.Struct)
        self.assertEqual(tuple(f.name for f in pair_data.formals), ("A", "B"))
        self.assertIsNone(pair_data.formals[0].default)
        self.assertEqual(expect(pair_data.formals[1].default, ast.IdType).name, "A")

    def test_prefix_cfg_attributes(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            import {
              cfg(os = macos)
              mac.clock { Clock }
            }

            cfg(os = linux)
            derive(PartialEq)
            struct S { x: Int32 }
              def bits() -> Int32 = 64

            cfg(os = windows, arch = aarch64)
            impl S =
              def bits() -> Int32 = 64
            """)
        )
        self.assertEqual(
            tuple((p.key, p.value) for p in file.imports[0].cfgs),
            (("os", "macos"),),
        )
        s_data, s_impl, s_derive, extra_impl = file.definitions
        self.assertEqual(
            tuple((p.key, p.value) for p in expect(s_data, ast.Struct).cfgs),
            (("os", "linux"),),
        )
        self.assertEqual(
            tuple((p.key, p.value) for p in expect(s_impl, ast.Impl).cfgs),
            (("os", "linux"),),
        )
        self.assertEqual(
            tuple((p.key, p.value) for p in expect(s_derive, ast.Impl).cfgs),
            (("os", "linux"),),
        )
        self.assertEqual(
            tuple((p.key, p.value) for p in expect(extra_impl, ast.Impl).cfgs),
            (("os", "windows"), ("arch", "aarch64")),
        )
        for bad in (
            "derive(PartialEq)\ncfg(os = linux)\nstruct S { x: Int32 }",
            "derive(PartialEq)\ncfg(os = linux)\nenum E | A",
        ):
            with self.subTest(bad=bad), self.assertRaises(UserError):
                parse_text(bad)


#
# Test helpers
#


def expression[T](text: str, cls: type[T]) -> T:
    owner = expect(
        parse_text("impl A = def f() = " + text).definitions[0],
        ast.Impl,
    )
    return expect(owner.defs[0].body, cls)


def parse_text(text: str) -> ast.File:
    return parser.parse(source.File(Path("test.volute"), text))


def expect[T](value: object, cls: type[T]) -> T:
    assert isinstance(value, cls), (type(value), cls)
    return value


def mutate(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


parser = Parser()


if __name__ == "__main__":
    unittest.main()
