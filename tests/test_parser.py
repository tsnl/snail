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
from volute.parser import ParseError, Parser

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
        with self.assertRaises(ParseError) as raised:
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

    def test_bare_fields_comments_and_definition_boundaries(self) -> None:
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
        self.assertEqual(file.comments, ("File header",))
        a, impl, b = file.definitions
        a, b = expect(a, ast.Struct), expect(b, ast.Struct)
        self.assertEqual(a.comments, ("First struct",))
        self.assertEqual(b.comments, ("Second struct",))
        self.assertEqual(a.field_list[0].comments, ("Field",))
        self.assertEqual(expect(impl, ast.Impl).comments, ("Its methods",))
        self.assertEqual(expect(impl, ast.Impl).def_list[0].comments, ("Method",))
        self.assertEqual(len(a.field_list), 2)
        with self.assertRaises(ParseError):
            parse_text("struct A impl A = def f() = 1 late: Int32")
        # A blank line before the first token attaches a header comment to the file.
        detached = parse_text("# detached\n\nstruct A")
        self.assertEqual(detached.comments, ("detached",))
        self.assertEqual(expect(detached.definitions[0], ast.Struct).comments, ())

    def test_literal_values_and_locations(self) -> None:
        node = expression('[001, 2.5e2, true, false, "é\\n", ()]', ast.ArrayExpr)
        items = node.elements
        self.assertEqual(expect(items[0], ast.IntExpr).value, 1)
        self.assertEqual(expect(items[1], ast.FloatExpr).value, 250.0)
        self.assertTrue(expect(items[2], ast.BoolExpr).value)
        self.assertFalse(expect(items[3], ast.BoolExpr).value)
        self.assertIsNone(expect(items[5], ast.ParenExpr).value)
        literal = expect(items[4], ast.StringExpr)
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
        # A format is split at its holes when it is parsed.
        format_ = expression(r'fmt("{{a}} {}\n{}", x, y.z(),)', ast.FmtExpr)
        self.assertEqual(format_.pieces, ("{a} ", "\n", ""))
        self.assertEqual(len(format_.arguments), 2)
        self.assertTrue(format_.trailing_comma)
        # `include_str` parses its literal path without reading the filesystem.
        included = expression('include_str("shaders/tri.wgsl")', ast.IncludeStrExpr)
        self.assertEqual(included.path, "shaders/tri.wgsl")
        self.assertFalse(included.trailing_comma)
        included_comma = expression('include_str("a.wgsl",)', ast.IncludeStrExpr)
        self.assertEqual(included_comma.path, "a.wgsl")
        self.assertTrue(included_comma.trailing_comma)
        for bad in ("include_str()", "include_str(x)", 'include_str("a", "b")'):
            with self.subTest(bad=bad), self.assertRaises(ParseError):
                parse_text(f"impl A = def f() = {bad}")
        # Every escape a string has.
        escaped = expression(r'"\n\r\t\0\\\"\u{e9}\u{1F41A}"', ast.StringExpr)
        self.assertEqual(escaped.value, '\n\r\t\0\\"é🐚')

    def test_types_and_declarations(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct A {
              x: [3]{
                v: Text,
              },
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
        array = expect(struct.field_list[0].declaration.type, ast.ArrayType)
        self.assertEqual(expect(array.length, ast.Const).value, 3)
        record = expect(array.element, ast.RecordType)
        self.assertTrue(record.trailing_comma)
        self.assertEqual(expect(record.fields[0].type, ast.IdType).name, "Text")
        self.assertEqual(expect(impl.trait, ast.IdType).name, "J")
        self.assertEqual(expect(impl.type, ast.IdType).name, "Pair")
        (formal,) = impl.formals
        self.assertEqual(formal.name, "T")
        self.assertEqual(
            [expect(b, ast.IdType).name for b in formal.bounds], ["I", "J"]
        )
        self.assertTrue(impl.def_list[0].params_trailing_comma)
        self.assertEqual(
            expect(impl.def_list[0].return_type, ast.PrimitiveType).name, "Bool"
        )
        self.assertIsNone(expect(trait.body[0], ast.Def).body)

    def test_operator_grouping(self) -> None:
        node = expression("var x = 1; 2 + 3 * 4; -x", ast.VarExpr)
        self.assertEqual(expect(node.init, ast.IntExpr).value, 1)
        sequence = expect(node.rest, ast.SequenceExpr)
        binary = expect(sequence.first, ast.BinaryExpr)
        self.assertEqual(binary.operator, "+")
        self.assertEqual(expect(binary.right, ast.BinaryExpr).operator, "*")
        self.assertEqual(expect(sequence.rest, ast.UnaryExpr).operator, "-")

    def test_condition_variants(self) -> None:
        node = expression("if x then x.run() else if true then 1 else 2", ast.IfExpr)
        self.assertIsInstance(node.condition, ast.LidExpr)
        self.assertIsInstance(
            expect(node.alternative, ast.IfExpr).condition, ast.BoolExpr
        )
        with self.assertRaises(ParseError):
            expression("if x: T = value then 1 else 2", ast.IfExpr)

    def test_calls_indices_and_records(self) -> None:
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
              {
                x=true,
              },
            ).items[0]
            """),
            ast.IndexExpr,
        )
        call = expect(
            expect(node.receiver, ast.DotExpr).receiver, ast.StaticMethodCallExpr
        )
        self.assertEqual(expect(call.receiver, ast.IdType).name, "Factory")
        self.assertTrue(call.arguments_trailing_comma)
        constructor = expect(call.arguments[0], ast.ConstructionExpr)
        array = expect(call.arguments[1], ast.ArrayExpr)
        record = expect(call.arguments[2], ast.RecordExpr)
        self.assertTrue(constructor.trailing_comma)
        self.assertEqual(constructor.type.name, "T")
        self.assertTrue(array.trailing_comma)
        self.assertTrue(record.trailing_comma)
        self.assertTrue(expect(record.fields[0].value, ast.BoolExpr).value)
        self.assertFalse(expression("[1]", ast.ArrayExpr).trailing_comma)
        self.assertFalse(expression("T {}", ast.ConstructionExpr).trailing_comma)

    def test_polymorphic_declarations_and_nested_arguments(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            # Box docs
            struct Box<
              T: Any,
            > { value: T }
            for<T: Any>
            impl Box<T> =
            # Method docs
            def convert<
              U: Any,
            >(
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
        self.assertEqual(box.comments, ("Box docs",))
        self.assertTrue(box.formals_trailing_comma)
        method = impl.def_list[0]
        self.assertEqual([f.name for f in method.formals], ["U"])
        self.assertTrue(method.formals_trailing_comma)
        self.assertTrue(expect(method.body, ast.ConstructionExpr).trailing_comma)
        call = expect(main.def_list[0].body, ast.StaticMethodCallExpr)
        self.assertTrue(call.type_arguments_trailing_comma)
        outer = expect(call.type_arguments[0], ast.IdType)
        inner = expect(outer.arguments[0], ast.IdType)
        self.assertEqual(expect(inner.arguments[0], ast.PrimitiveType).name, "Int32")
        generic_recv = expression("Span<Int32>::name()", ast.StaticMethodCallExpr)
        self.assertEqual(generic_recv.receiver.name, "Span")
        self.assertEqual(
            expect(generic_recv.receiver.arguments[0], ast.PrimitiveType).name, "Int32"
        )
        self.assertEqual(generic_recv.method, "name")

    def test_generic_parameter_suffixes(self) -> None:
        file = parse_text(
            "struct Pair<T: Any, U: Any> for<T: Any, U: Any> impl Pair<T, U> = def choose<V: Any>(self, value: V) = value"
        )
        pair = expect(file.definitions[0], ast.Struct)
        self.assertEqual([f.name for f in pair.formals], ["T", "U"])
        self.assertFalse(pair.formals_trailing_comma)
        method = expect(file.definitions[1], ast.Impl).def_list[0]
        self.assertEqual([f.name for f in method.formals], ["V"])
        self.assertFalse(method.formals_trailing_comma)
        self.assertEqual(method.self_kind, "value")
        for text in (
            "for T struct Box",
            "for (T) struct Box",
            "for <T> struct Box",
            "struct Box for T impl Box = def get(self) = self",
            "struct Box<>",
            "struct Box impl Box = def get<>(self) = self",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_text(text)

    def test_self_parameter_and_formal_convention(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct Box<T: Any> { value: T }
            for<T: Any>
            impl Box<T> =
              def get(
                self,
              ) = self.value
              def make(
                x: T,
              ) = x
            """)
        )
        box = expect(file.definitions[0], ast.Struct)
        self.assertFalse(box.formals_trailing_comma)
        instance, static = expect(file.definitions[1], ast.Impl).def_list
        self.assertEqual(instance.self_kind, "value")
        self.assertEqual(instance.params, ())
        self.assertTrue(instance.params_trailing_comma)
        self.assertIsNone(static.self_kind)
        self.assertEqual(len(static.params), 1)
        for text in (
            "module M =",
            "struct A impl A = def f() = A.x",
            "struct A impl A = def f() = A::x",
            "struct A impl A = def f() = A.g()",
            "struct A impl A = def f(x, self) = x",
            "struct A impl A = def f(self: A) = self",
            "struct A impl A = def f(self, self) = self",
            "struct A impl A = def f() = var self = 1; self",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_text(text)

    def test_parser_uses_text_without_reading_path(self) -> None:
        file = source.File(Path("/nonexistent/volute-input.volute"), "struct A")
        parsed = parser.parse(file)
        self.assertIs(parsed.loc.source, file)
        self.assertEqual(expect(parsed.definitions[0], ast.Struct).name, "A")

    def test_conversions_and_var_annotations(self) -> None:
        node = expression("var x: Int64 = Int64(1); Float32(x)", ast.VarExpr)
        self.assertEqual(expect(node.pattern, ast.BindPattern).name, "x")
        self.assertEqual(expect(node.type, ast.PrimitiveType).name, "Int64")
        conversion = expect(node.init, ast.ConversionExpr)
        self.assertEqual(conversion.type.name, "Int64")
        self.assertEqual(expect(node.rest, ast.ConversionExpr).type.name, "Float32")
        self.assertIsNone(expression("var x = 1; x", ast.VarExpr).type)

    def test_enums_and_matches(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            enum List<T: Any>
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
        list_ = expect(file.definitions[0], ast.Enum)
        self.assertEqual([c.name for c in list_.cases], ["Empty", "Cons"])
        self.assertEqual(list_.cases[0].fields, ())
        self.assertEqual(
            [f.declaration.name for f in list_.cases[1].fields], ["head", "tail"]
        )
        self.assertEqual(len(list_.def_list), 1)
        self.assertTrue(list_.def_list[0].noa)
        body = expect(
            expect(file.definitions[1], ast.Struct).def_list[0].body, ast.MatchExpr
        )
        self.assertIsInstance(body.value, ast.CaseExpr)
        first, second, third = body.arms
        cons = expect(first.pattern, ast.CasePattern)
        self.assertEqual((cons.type, cons.case), ("List", "Cons"))
        head, tail = cons.fields
        self.assertEqual((head.name, tail.name), ("head", "tail"))
        literal = expect(head.pattern, ast.LiteralPattern)
        self.assertEqual(expect(literal.value, ast.IntExpr).value, -1)
        self.assertIsNone(tail.pattern)
        inner = expect(expect(first.body, ast.ParenExpr).value, ast.BinaryExpr)
        self.assertEqual(inner.operator, "|")
        point = expect(second.pattern, ast.StructPattern)
        self.assertIsNone(point.fields[0].pattern)
        self.assertIsInstance(point.fields[1].pattern, ast.LiteralPattern)
        self.assertEqual(expect(third.pattern, ast.BindPattern).name, "other")
        made = expect(third.body, ast.CaseExpr)
        self.assertEqual(
            (made.case, [f.name for f in made.fields]), ("Cons", ["head", "tail"])
        )
        # A case holds named fields or nothing: no tuple, and no empty braces.
        for text in (
            "enum E = A(Int32)",
            "enum E = A {}",
            "enum E | A struct S impl S = def f() = E::A(1)",
            "enum E | A struct S impl S = def f() = E::A {}",
            "enum E | A struct S impl S = def f(e: E) = match e with | E::A(x) -> ()",
            "enum E | A struct S impl S = def f() = E.A",
            "enum E | A struct S impl S = def f(e: E) = match e with | E.A -> ()",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_text(text)

    def test_bars_end_match_arms(self) -> None:
        # An arm's body ends at a bar, even inside the forms that run right.
        node = expression(
            "match x with | 1 -> if c then 2 else 3 | 2 -> (var y = 4; y) "
            "| 4 -> 5 | _ -> 6",
            ast.MatchExpr,
        )
        self.assertEqual(len(node.arms), 4)
        self.assertIsInstance(node.arms[0].body, ast.IfExpr)
        self.assertIsInstance(
            expect(node.arms[1].body, ast.ParenExpr).value, ast.VarExpr
        )
        self.assertIsInstance(node.arms[2].pattern, ast.LiteralPattern)
        self.assertIsInstance(node.arms[3].pattern, ast.WildcardPattern)
        # Outside an arm, a bar is bitwise or, and binds loosest.
        self.assertEqual(expression("1 + 2 | 3", ast.BinaryExpr).operator, "|")
        with self.assertRaises(ParseError):
            parse_text("impl A = def f() = match x with | 1 -> 2 | 3")

    def test_precedence_is_the_shape_of_the_grammar(self) -> None:
        # Tighter levels nest inside looser ones; each level is left-associative.
        node = expression("a or b and c == d + e * -f; g", ast.SequenceExpr)
        or_ = expect(node.first, ast.BinaryExpr)
        self.assertEqual(or_.operator, "or")
        and_ = expect(or_.right, ast.BinaryExpr)
        self.assertEqual(and_.operator, "and")
        eq = expect(and_.right, ast.BinaryExpr)
        add = expect(eq.right, ast.BinaryExpr)
        self.assertEqual(expect(add.right, ast.BinaryExpr).operator, "*")
        left = expect(expression("a - b - c", ast.BinaryExpr).left, ast.BinaryExpr)
        self.assertEqual(left.operator, "-")
        # `&`, `^`, and `|` bind tighter than comparisons, with `&` > `^` > `|`.
        test = expression("x & 1 == 0 and y ^ z & 1 != m << 2", ast.BinaryExpr)
        self.assertEqual(test.operator, "and")
        bit = expect(test.left, ast.BinaryExpr)
        self.assertEqual(bit.operator, "==")
        self.assertEqual(expect(bit.left, ast.BinaryExpr).operator, "&")
        differs = expect(test.right, ast.BinaryExpr)
        xor = expect(differs.left, ast.BinaryExpr)
        self.assertEqual((differs.operator, xor.operator), ("!=", "^"))
        self.assertEqual(expect(xor.right, ast.BinaryExpr).operator, "&")
        self.assertEqual(expect(differs.right, ast.BinaryExpr).operator, "<<")
        or_eq = expression("a | b == c", ast.BinaryExpr)
        self.assertEqual(or_eq.operator, "==")
        self.assertEqual(expect(or_eq.left, ast.BinaryExpr).operator, "|")
        or_and = expression("a | b and c", ast.BinaryExpr)
        self.assertEqual(or_and.operator, "and")
        self.assertEqual(expect(or_and.left, ast.BinaryExpr).operator, "|")
        xor_or = expression("a ^ b | c", ast.BinaryExpr)
        self.assertEqual(xor_or.operator, "|")
        self.assertEqual(expect(xor_or.left, ast.BinaryExpr).operator, "^")
        # Inside a match arm, bitwise `|` requires parentheses while comparisons work bare.
        arm_match = expression(
            "match x with | 1 -> a == b | 2 -> (a | b == c) | _ -> 0",
            ast.MatchExpr,
        )
        self.assertEqual(expect(arm_match.arms[0].body, ast.BinaryExpr).operator, "==")
        inner_eq = expect(
            expect(arm_match.arms[1].body, ast.ParenExpr).value, ast.BinaryExpr
        )
        self.assertEqual(inner_eq.operator, "==")
        self.assertEqual(expect(inner_eq.left, ast.BinaryExpr).operator, "|")
        # An open form ends an expression and takes everything after it but a
        # `;`, which goes on with the block; it is never an operator's operand.
        node = expression("x; if c then a else b | z; y", ast.SequenceExpr)
        rest = expect(node.rest, ast.SequenceExpr)
        if_ = expect(rest.first, ast.IfExpr)
        self.assertEqual(expect(if_.alternative, ast.BinaryExpr).operator, "|")
        self.assertIsInstance(rest.rest, ast.LidExpr)
        self.assertIsInstance(
            expression("a + (if c then x else y)", ast.BinaryExpr).right, ast.ParenExpr
        )
        with self.assertRaises(ParseError):
            expression("a + if c then x else y", ast.BinaryExpr)

    def test_blocks_nest_in_parentheses(self) -> None:
        # A def's body is a block: a chain of `var` bindings and expressions,
        # each ended by `;`, then a value.
        node = expression("var x = 1; a.f(x); x", ast.VarExpr)
        rest = expect(node.rest, ast.SequenceExpr)
        self.assertIsInstance(rest.first, ast.MethodCallExpr)
        self.assertIsInstance(rest.rest, ast.LidExpr)
        # Anywhere else, a block is written in parentheses.
        branch = expression("if c then (var y = 1; y) else 2", ast.IfExpr).consequence
        self.assertIsInstance(expect(branch, ast.ParenExpr).value, ast.VarExpr)
        for text in (
            "if c then var y = 1; y else 2",
            "a.f(var y = 1; y)",
            "var x = var y = 1; y; x",
            "match x with | 1 -> var y = 1; y",
            "if c then x; y else z",
            "x; y;",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                expression(text, ast.Expr)

    def test_assignment(self) -> None:
        # `<-` is the loosest form, and its target is any operand.
        node = expression("p.x[i] <- a | b; p", ast.SequenceExpr)
        assign = expect(node.first, ast.AssignExpr)
        target = expect(assign.target, ast.IndexExpr)
        self.assertEqual(expect(target.receiver, ast.DotExpr).member, "x")
        self.assertEqual(expect(assign.value, ast.BinaryExpr).operator, "|")
        sum_ = expect(expression("1 + n <- 2", ast.AssignExpr).target, ast.BinaryExpr)
        self.assertEqual(sum_.operator, "+")
        # What it sets may end in an open form; in a match arm, `<-` leaves the
        # bar out, as an arm's body does.
        assign = expression("best <- if a > b then a else b", ast.AssignExpr)
        self.assertIsInstance(assign.value, ast.IfExpr)
        if_ = expression("if c then n <- 1 else n <- 2", ast.IfExpr)
        self.assertIsInstance(if_.alternative, ast.AssignExpr)
        match = expression("match x with | 1 -> n <- 1 | _ -> ()", ast.MatchExpr)
        self.assertIsInstance(match.arms[0].body, ast.AssignExpr)
        # `<-` is one token, so `<` then `-` is written with a space.
        self.assertIsInstance(expression("n<-1", ast.AssignExpr), ast.AssignExpr)
        self.assertEqual(expression("n < -1", ast.BinaryExpr).operator, "<")
        # Like every tier, `<-` is left-associative: `a <- b` is the target here.
        chained = expression("a <- b <- c", ast.AssignExpr)
        self.assertIsInstance(chained.target, ast.AssignExpr)
        with self.assertRaises(ParseError):
            expression("var n <- 1; n", ast.Expr)

    def test_loops(self) -> None:
        # `while` desugars in the parser into `loop (if cond then body else break)`.
        node = expression("while i < n do (i <- i + 1); i", ast.SequenceExpr)
        while_ = expect(node.first, ast.LoopExpr)
        step = expect(while_.body, ast.IfExpr)
        self.assertIsInstance(step.condition, ast.BinaryExpr)
        self.assertIsInstance(
            expect(step.consequence, ast.ParenExpr).value, ast.AssignExpr
        )
        self.assertIsInstance(step.alternative, ast.BreakExpr)
        loop = expression("loop (if d then break else continue)", ast.LoopExpr)
        if_ = expect(expect(loop.body, ast.ParenExpr).value, ast.IfExpr)
        self.assertIsInstance(if_.consequence, ast.BreakExpr)
        self.assertIsInstance(if_.alternative, ast.ContinueExpr)
        # `Never`, the type of `break` and `continue`, is written as a type.
        written = expression("var x: Never = y; x", ast.VarExpr).type
        self.assertEqual(expect(written, ast.PrimitiveType).name, "Never")
        # A loop's body is closed, so a loop ends a match arm as it ends a block.
        match = expression("match x with | 1 -> loop (break) | _ -> ()", ast.MatchExpr)
        self.assertIsInstance(match.arms[0].body, ast.LoopExpr)
        for text in ("while c do i <- 1", "loop i <- 1", "break + 1"):
            with self.subTest(text=text), self.assertRaises(ParseError):
                expression(text, ast.Expr)

    def test_nested_matches_and_type_arguments(self) -> None:
        # A match in an arm, any arm, is written in parentheses.
        node = expression(
            "match a with | 1 -> (match b with | _ -> 4) | _ -> (match c with | _ -> 5)",
            ast.MatchExpr,
        )
        self.assertEqual(len(node.arms), 2)
        for text in (
            "match a with | 1 -> 2 | _ -> match b with | 3 -> 4",
            "match a with | 1 -> match b with | _ -> 4 | 2 -> 5",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                expression(text, ast.MatchExpr)
        # `x.f < y` compares; explicit type arguments follow `::`.
        self.assertEqual(expression("x.f < y", ast.BinaryExpr).operator, "<")
        call = expression("x.f::<Int32>(y)", ast.MethodCallExpr)
        self.assertEqual(len(call.type_arguments), 1)
        # `derive` is reserved, so it ends an expression and begins a definition.
        _, struct = parse_text("impl A = def f() = x derive(Eq) struct S").definitions
        self.assertEqual([d.name for d in expect(struct, ast.Struct).derives], ["Eq"])

    def test_receivers_are_closed_forms(self) -> None:
        node = expression("if c then a else b.f()", ast.IfExpr)
        self.assertIsInstance(node.alternative, ast.MethodCallExpr)
        call = expression("(if c then a else b).f()", ast.MethodCallExpr)
        self.assertIsInstance(call.receiver, ast.ParenExpr)

    def test_comments_attach_to_what_follows(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            impl A =
              # Doubled.
              def f() = x
            # Not f's: a blank line or code would end the run.
            # Equal by value.
            derive(Eq)
            struct S {
              # The count.
              n: Int32
            }
            """)
        )
        impl, struct = file.definitions
        self.assertEqual(expect(impl, ast.Impl).def_list[0].comments, ("Doubled.",))
        self.assertIsInstance(expect(impl, ast.Impl).def_list[0].body, ast.LidExpr)
        struct = expect(struct, ast.Struct)
        self.assertEqual(
            struct.comments,
            ("Not f's: a blank line or code would end the run.", "Equal by value."),
        )
        self.assertEqual([d.name for d in struct.derives], ["Eq"])
        self.assertEqual(struct.field_list[0].comments, ("The count.",))

    def test_a_comment_in_a_list_is_not_an_item(self) -> None:
        record = expression("{ a = 1, # one\n b = 2 }", ast.RecordExpr)
        self.assertEqual([f.name for f in record.fields], ["a", "b"])
        call = expression("a.f(1, # one\n 2)", ast.MethodCallExpr)
        self.assertEqual(len(call.arguments), 2)
        module = parse_text(
            "impl A = def f(x: Int32, # one\n r: { a: Int32, # the a\n b: Int32 }) = r"
        )
        def_ = expect(module.definitions[0], ast.Impl).def_list[0]
        self.assertEqual([p.name for p in def_.params], ["x", "r"])
        record_type = expect(def_.params[1].type, ast.RecordType)
        self.assertEqual([f.name for f in record_type.fields], ["a", "b"])

    def test_zed_highlights_name_what_the_grammar_has(self) -> None:
        # Zed drops a whole query that names a node the grammar does not have.
        root = Path(__file__).resolve().parents[1]
        text = (root / "editors/zed/languages/volute/highlights.scm").read_text()
        language = tree_sitter.Language(tree_sitter_volute.language())
        query = tree_sitter.Query(language, text)
        tree = tree_sitter.Parser(language).parse(
            b'struct A impl A = def f(n: Int32) -> Never = # spin\n (var s = include_str("a.wgsl"); loop (n <- n + 1; break))'
        )
        captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
        spelled = {
            name: {(n.text or b"").decode() for n in nodes}
            for name, nodes in captures.items()
        }
        self.assertLessEqual(
            {"impl", "def", "include_str", "loop", "break"}, spelled["keyword"]
        )
        self.assertLessEqual({"<-", "+"}, spelled["operator"])
        self.assertEqual(spelled["comment"], {"# spin"})
        self.assertLessEqual({"Int32", "Never"}, spelled["type.builtin"])

    def test_trait_members(self) -> None:
        file = parse_text("trait I = def f(self) -> Int32 def g(self, x: Int32) = x")
        trait = expect(file.definitions[0], ast.Trait)
        abstract, concrete = trait.body
        self.assertEqual(abstract.self_kind, "value")
        self.assertIsNone(abstract.body)
        self.assertIsNotNone(concrete.body)

    def test_empty_forms(self) -> None:
        self.assertEqual(parse_text("").definitions, ())
        self.assertEqual(expression("[]", ast.ArrayExpr).elements, ())
        self.assertEqual(expression("{}", ast.RecordExpr).fields, ())
        self.assertIsNone(expression("()", ast.ParenExpr).value)
        # A file states only the clauses it uses, the export first.
        file = parse_text("export { A } import { m { B } } struct A")
        self.assertEqual((len(file.exports), len(file.imports)), (1, 1))
        self.assertEqual(parse_text("import { m { B } }").exports, ())
        self.assertEqual(parse_text("export {} import {}").imports, ())
        with self.assertRaises(ParseError):
            parse_text("import { m { B } } export { A }")
        # What has nothing in it has no braces and no `=` either.
        file = parse_text("struct Marker trait Any impl Marker: Any impl Marker")
        marker, any_, with_trait, own = file.definitions
        self.assertEqual(expect(marker, ast.Struct).field_list, ())
        self.assertEqual(expect(any_, ast.Trait).body, ())
        self.assertEqual(expect(with_trait, ast.Impl).def_list, ())
        self.assertIsNone(expect(own, ast.Impl).trait)
        for text in (
            "struct Marker {}",
            "trait Any =",
            "struct A impl A =",
            "trait T struct A impl A: T =",
        ):
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_text(text)

    def test_invalid_syntax_has_location(self) -> None:
        for text in [
            "struct A impl A = def f() = var mut x = 1; x",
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
        ]:
            with self.subTest(text=text), self.assertRaises(ParseError) as raised:
                parse_text(text)
            self.assertEqual(raised.exception.loc.source.path, Path("test.volute"))
            self.assertEqual(raised.exception.id, "invalid-syntax")
        # The innermost error is reported: the line of the mistake, not the
        # def the parser gave up on, and a token it skipped by name.
        places = {
            "struct A\nimpl A =\n  def f() =\n    var x = 1\n    A::g(x)\n": (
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
            with self.subTest(text=text), self.assertRaises(ParseError) as raised:
                parse_text(text)
            self.assertEqual(raised.exception.loc.span.beg.line + 1, line)
            self.assertEqual(raised.exception.message, message)

    def test_file_reading_preserves_crlf_and_supplied_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.volute"
            path.write_bytes(b"impl A =\r\ndef f() = 1\r\n")
            file = parser.parse(source.File(path, path.read_bytes().decode("utf-8")))
            value = expect(file.definitions[0], ast.Impl).def_list[0].body
            assert value is not None
            self.assertEqual(value.loc.span.beg.line, 1)
            self.assertEqual(value.loc.span.beg.column, 10)
            self.assertEqual(file.loc.source.text.encode(), path.read_bytes())
            self.assertEqual(parser.parse(source.File(path, "")).definitions, ())

    def test_cli_requires_entry_and_writes_all_stages(self) -> None:
        path = Path(__file__).resolve().parents[1] / "examples/fibonacci.volute"
        command = [sys.executable, "-m", "volute.cli", "build", str(path)]
        missing = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("entry", missing.stderr)
        old_target = subprocess.run(
            [*command, "Fibonacci", "--target", "node"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(old_target.returncode, 2)
        removed_emit = subprocess.run(
            [*command, "Fibonacci", "--emit", "ast"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(removed_emit.returncode, 2)
        removed_runtime = subprocess.run(
            [*command, "Fibonacci", "--runtime-wasm", "runtime.wasm"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(removed_runtime.returncode, 2)
        no_command = subprocess.run(
            [sys.executable, "-m", "volute.cli", str(path), "Fibonacci"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(no_command.returncode, 2)
        bad_opt = subprocess.run(
            [*command, "Fibonacci", "-O9"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_opt.returncode, 2)
        for target in ("nodejs", "browser"):
            with self.subTest(target=target):
                result = subprocess.run(
                    [*command, "Fibonacci", "--target", target, "-O0"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                entry_path = Path(result.stdout.strip())
                self.assertTrue(entry_path.is_file())
                self.assertIn(
                    "File(", entry_path.with_name("Fibonacci.ast").read_text()
                )
                self.assertTrue(
                    entry_path.with_name("Fibonacci.wasm")
                    .read_bytes()
                    .startswith(b"\x00asm")
                )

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
                for entry in ("Main", "Other"):
                    command = [
                        sys.executable,
                        "-m",
                        "volute.cli",
                        "build",
                        str(path),
                        entry,
                    ]
                    result = subprocess.run(
                        command, cwd=root, capture_output=True, text=True
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    out_dir = Path("build/volute") / f"example.part-{digest}-{entry}"
                    self.assertEqual(result.stdout.strip(), str(out_dir / "main.mjs"))
                    for suffix in (".ast", ".wasm"):
                        self.assertTrue((root / out_dir / f"{entry}{suffix}").is_file())
                removed = subprocess.run(
                    [*command, "-o", "elsewhere"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(removed.returncode, 2)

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
                    "Main",
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / result.stdout.strip()).is_file())

    def test_example_and_cli(self) -> None:
        path = Path(__file__).resolve().parents[1] / "examples/fibonacci.volute"
        self.assertEqual(
            len(
                parser.parse(
                    source.File(path, path.read_bytes().decode("utf-8"))
                ).definitions
            ),
            2,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "volute.cli",
                "build",
                str(path),
                "Fibonacci",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        entry_path = Path(result.stdout.strip())
        self.assertIn("File(", entry_path.with_name("Fibonacci.ast").read_text())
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
                    "A",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(bad), result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_pointer_types_and_operators(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct Node { value: Int32, next: Option<&Node>, parent: ^Node, raw: *Int32 }
            impl Node =
              def bump(&self, by: Int32) = *(&self.value) <- value + by
              def weak(&self) -> ^Node = ^self
              def shift(*self, by: Int32) = self.value <- value + by
            """)
        )
        node = expect(file.definitions[0], ast.Struct)
        fields = {f.declaration.name: f.declaration.type for f in node.field_list}
        opt = expect(fields["next"], ast.IdType)
        self.assertEqual(expect(opt.arguments[0], ast.PtrType).kind, "strong")
        self.assertEqual(expect(fields["parent"], ast.PtrType).kind, "weak")
        self.assertEqual(expect(fields["raw"], ast.PtrType).kind, "raw")
        impl = expect(file.definitions[1], ast.Impl)
        self.assertEqual(impl.def_list[0].self_kind, "strong")
        self.assertEqual(impl.def_list[1].self_kind, "strong")
        self.assertEqual(impl.def_list[2].self_kind, "raw")
        assign = expect(impl.def_list[0].body, ast.AssignExpr)
        self.assertEqual(expect(assign.target, ast.UnaryExpr).operator, "*")
        self.assertEqual(expect(impl.def_list[1].body, ast.UnaryExpr).operator, "^")

    def test_extern_struct(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct extern GpuBuffer
              extern def destroy(self) noa from "webgpu__buffer_destroy"
              def noop(self) noa = ()
            struct Plain { x: Int32 }
            """)
        )
        gpu_buf = expect(file.definitions[0], ast.Struct)
        plain = expect(file.definitions[1], ast.Struct)
        self.assertTrue(gpu_buf.is_extern)
        self.assertEqual(gpu_buf.name, "GpuBuffer")
        self.assertEqual(gpu_buf.field_list, ())
        self.assertEqual(len(gpu_buf.def_list), 2)
        self.assertFalse(gpu_buf.def_list[0].is_intrinsic)
        self.assertFalse(plain.is_extern)

    def test_intrinsic_def(self) -> None:
        file = parse_text(
            textwrap.dedent("""\
            struct Mem
              intrinsic def size_of<T: Any>() noa -> USize from "size_of"
            enum E
              | A
              intrinsic def tag(self) noa -> UInt32 from "word0"
            for<T: Any>
            impl *T =
              intrinsic def addr(self) noa -> USize from "id"
            """)
        )
        mem = expect(file.definitions[0], ast.Struct)
        enum_decl = expect(file.definitions[1], ast.Enum)
        impl_decl = expect(file.definitions[2], ast.Impl)
        self.assertTrue(mem.def_list[0].is_intrinsic)
        self.assertEqual(mem.def_list[0].link_name, "size_of")
        self.assertIsNone(mem.def_list[0].body)
        self.assertTrue(enum_decl.def_list[0].is_intrinsic)
        self.assertEqual(enum_decl.def_list[0].link_name, "word0")
        self.assertTrue(impl_decl.def_list[0].is_intrinsic)
        self.assertEqual(impl_decl.def_list[0].link_name, "id")


#
# Test helpers
#


def expression[T: ast.Expr](text: str, cls: type[T]) -> T:
    owner = expect(
        parse_text("impl A = def f() = " + text).definitions[0],
        ast.Impl,
    )
    return expect(owner.def_list[0].body, cls)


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
