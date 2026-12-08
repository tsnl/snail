import dataclasses
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from hashlib import sha256
from pathlib import Path
from typing import cast

from test_backend import HAS_TOOLS

from snail import ast, feedback, tree
from snail.feedback import UserError
from snail.parser import Parser

__all__ = ["ParserTests", "parse_text"]


#
# Tests
#


class ParserTests(unittest.TestCase):
    #
    # Modules and definitions
    #

    def test_parser_reuses_instance_and_keeps_sources_separate(self) -> None:
        reusable = Parser()
        engine = reusable.tree_sitter_parser
        first_source = feedback.Module(Path("first.snail"), "def First := struct {};")
        second_source = feedback.Module(
            Path("second.snail"), "def Second := struct {};"
        )
        first = reusable.parse(first_source)
        with self.assertRaises(UserError) as raised:
            reusable.parse(feedback.Module(Path("broken.snail"), in_def("[")))
        second = reusable.parse(second_source)
        self.assertIs(reusable.tree_sitter_parser, engine)
        self.assertIs(first.loc.module, first_source)
        self.assertIs(second.loc.module, second_source)
        self.assertEqual(expect(first.definitions[0], ast.Struct).name, "First")
        self.assertEqual(expect(second.definitions[0], ast.Struct).name, "Second")
        self.assertEqual(raised.exception.loc.module.path, Path("broken.snail"))

    def test_comments_and_definition_boundaries(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            # Module
            #
            #More

            # First struct
            def A := struct
            # The struct's too: its fields are on one line, with no trailing comma.
            { value: i32
            , other: string };
            # Its methods
            impl A {
                # Method
                def f(): i32 = 1;
            }
            # Second struct
            def B := struct {};
            """)
        )
        self.assertEqual(module.comments, ("Module", "", "More"))
        a, impl, b = module.definitions
        a, b = expect(a, ast.Struct), expect(b, ast.Struct)
        self.assertEqual(
            a.comments,
            (
                "First struct",
                "The struct's too: its fields are on one line, with no trailing comma.",
            ),
        )
        self.assertEqual(b.comments, ("Second struct",))
        self.assertEqual(a.fields[0].comments, ())
        self.assertEqual(len(a.fields), 2)
        self.assertFalse(a.fields_trailing_comma)
        self.assertEqual(expect(impl, ast.Impl).comments, ("Its methods",))
        self.assertEqual(expect(impl, ast.Impl).members[0].comments, ("Method",))
        # Every def ends at its `;`, and an impl at its brace.
        self.assert_parse_error(
            "invalid-syntax",
            "def A := struct {} def B := struct {};",
            "impl A { def f(): i32 = 1; } late: i32",
            "def f(): i32 = 1",
        )
        # Right above the first definition, a comment is the definition's.
        self.assertEqual(
            parse_text("#| A's\ndef A := struct {};").definitions[0].comments,
            ("| A's",),
        )

    def test_types_and_declarations(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            def A := struct {
                x: Arr({
                    v: string,
                }, 3),
            };
            for[T: I + J]
            impl Pair(T, A): J {
                def f(
                    arg: u32,
                ): bool = true;
            }
            def I := trait { def f(self, x: f64): unit; };
            """)
        )
        struct = expect(module.definitions[0], ast.Struct)
        impl = expect(module.definitions[1], ast.Impl)
        trait = expect(module.definitions[2], ast.Trait)
        self.assertTrue(struct.fields_trailing_comma)
        # A type is an expression: a name, or a call of one with its arguments.
        array = expect(struct.fields[0].type, ast.CallExpr)
        self.assertEqual(name_of(array.callee), "Arr")
        self.assertFalse(array.arguments_trailing_comma)
        record, length = array.arguments
        self.assertEqual(expect(length, ast.IntExpr).value, 3)
        record = expect(record, ast.RecordType)
        self.assertTrue(record.trailing_comma)
        field = record.fields[0]
        self.assertEqual((field.name, name_of(field.type)), ("v", "string"))
        self.assertEqual(name_of(impl.trait), "J")
        pair = expect(impl.type, ast.CallExpr)
        self.assertEqual(
            (name_of(pair.callee), names(pair.arguments)), ("Pair", ["T", "A"])
        )
        (formal,) = impl.formals
        self.assertEqual((formal.name, names(formal.bounds)), ("T", ["I", "J"]))
        self.assertFalse(impl.formals_trailing_comma)
        self.assertTrue(impl.members[0].params_trailing_comma)
        self.assertEqual(name_of(impl.members[0].return_type), "bool")
        self.assertIsNone(trait.members[0].body)

    def test_polymorphic_declarations_and_nested_arguments(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            # Box docs
            def Box(
                T: Type,
            ) := struct { value: T };
            for[T: Type]
            impl Box(T) {
                # Method docs
                for[U: Type,]
                def convert(
                    x: U,
                ): Box(U) = Box(U) {
                    value = x,
                };
            }
            def main(): unit = Factory.make(
                Box(Box(i32)),
                Box { value = 1 },
            );
            """)
        )
        box = expect(module.definitions[0], ast.Struct)
        impl = expect(module.definitions[1], ast.Impl)
        (main,) = module.functions
        self.assertEqual(box.comments, ("Box docs",))
        (formal,) = box.formals
        self.assertEqual((formal.name, names(formal.bounds)), ("T", ["Type"]))
        self.assertTrue(box.formals_trailing_comma)
        method = impl.members[0]
        self.assertEqual(method.comments, ("Method docs",))
        self.assertEqual([f.name for f in method.formals], ["U"])
        self.assertTrue(method.formals_trailing_comma)
        self.assertTrue(method.params_trailing_comma)
        made = expect(method.body, ast.ConstructionExpr)
        self.assertEqual(names(expect(made.type, ast.CallExpr).arguments), ["U"])
        self.assertTrue(made.trailing_comma)
        # A type is passed as any argument is, and nests as a call does.
        call = expect(main.body, ast.MethodCallExpr)
        self.assertTrue(call.arguments_trailing_comma)
        outer = expect(call.arguments[0], ast.CallExpr)
        inner = expect(outer.arguments[0], ast.CallExpr)
        self.assertEqual(names(inner.arguments), ["i32"])
        self.assertIsInstance(call.arguments[1], ast.ConstructionExpr)

    def test_type_parameters_and_binders(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            def Pair(T: Type, U: Type) := struct {};
            for[T: Display + Eq, n: usize]
            impl Pair(T, Arr(T, n)) {
                for[V: Type]
                def choose(self, value: V): V = value;
            }
            """)
        )
        pair = expect(module.definitions[0], ast.Struct)
        self.assertEqual([f.name for f in pair.formals], ["T", "U"])
        self.assertFalse(pair.formals_trailing_comma)
        impl = expect(module.definitions[1], ast.Impl)
        # A binder bounded by `usize` is a const formal, a number; any other
        # is a type's, with the traits it implements.
        element, length = impl.formals
        self.assertEqual(
            (element.name, names(element.bounds), element.type),
            ("T", ["Display", "Eq"], None),
        )
        self.assertEqual(
            (length.name, length.bounds, name_of(length.type)), ("n", (), "usize")
        )
        method = impl.members[0]
        self.assertEqual([f.name for f in method.formals], ["V"])
        self.assertFalse(method.formals_trailing_comma)
        self.assertTrue(method.has_self)
        self.assert_parse_error(
            "invalid-syntax",
            "for T def f(): unit = ();",
            "for(T: Type) def f(): unit = ();",
            "for[] def f(): unit = ();",
            "for[T] def f(): unit = ();",
            "impl[T: Type] A(T) {}",
            "def Box[T: Type] := struct {};",
            # A type's parameters are in its parentheses, and a trait has none.
            "for[T: Type] def Box(x: T) := struct {};",
            "def Show(T: Type) := trait {};",
            "for[T: Eq] def Show := trait {};",
            # An extern takes no type parameters.
            'for[T: Type] extern def f(x: T): unit from "f";',
        )

    def test_self_parameter_and_formal_convention(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            def Box(T: Type) := struct { value: T };
            for[T: Type]
            impl Box(T) {
                def get(
                    self,
                ): T = self.value;
                def make(
                    x: T,
                ): Box(T) = Box(T) { value = x };
            }
            """)
        )
        box = expect(module.definitions[0], ast.Struct)
        self.assertFalse(box.formals_trailing_comma)
        instance, static = expect(module.definitions[1], ast.Impl).members
        self.assertTrue(instance.has_self)
        self.assertEqual(instance.params, ())
        self.assertTrue(instance.params_trailing_comma)
        self.assertFalse(static.has_self)
        self.assertEqual([p.name for p in static.params], ["x"])
        self.assert_parse_error(
            "invalid-syntax",
            "module M;",
            "impl A { def f(x: i32, self): i32 = x; }",
            "impl A { def f(self: A): A = self; }",
            "impl A { def f(self, self): A = self; }",
            "impl A { def f(): i32 = { let self = 1; self }; }",
            # A method takes parameters, and a type or a function takes no self.
            "impl A { def f: i32 = 1; }",
            "def Box(self) := struct {};",
            "def f(self): i32 = 1;",
            'extern def f(self): i32 from "x";',
        )

    def test_every_name_is_one_kind_of_identifier(self) -> None:
        module = parse_text("def Main := struct {}; def main(): Main = Main {};")
        self.assertEqual(expect(module.definitions[0], ast.Struct).name, "Main")
        (main,) = module.functions
        self.assertEqual((main.name, name_of(main.return_type)), ("main", "Main"))
        # A builtin type is named as any value is; an underscore followed by
        # nothing but digits and underscores is a hole.
        block = expression(
            "{ let Main = main; let _1a = i32; let __1 = Type; _1a }", ast.Block
        )
        upper, lower, hole = (expect(s, ast.LetStatement) for s in block.statements)
        self.assertEqual(expect(upper.pattern, ast.BindPattern).name, "Main")
        self.assertEqual(expect(lower.pattern, ast.BindPattern).name, "_1a")
        self.assertIsInstance(hole.pattern, ast.WildcardPattern)
        self.assertEqual(
            [name_of(upper.init), name_of(lower.init), name_of(hole.init)],
            ["main", "i32", "Type"],
        )
        self.assertEqual(name_of(block.value), "_1a")
        # A reserved word names nothing, and neither does a hole.
        self.assert_parse_error(
            "invalid-syntax",
            "def struct: i32 = 1;",
            "def Fn: i32 = 1;",
            "def f(fmt: i32): unit = ();",
            "def 1x: i32 = 1;",
            "def _: i32 = 1;",
        )

    def test_parser_uses_text_without_reading_path(self) -> None:
        module = feedback.Module(
            Path("/nonexistent/snail-input.snail"), "def A := struct {};"
        )
        parsed = parser.parse(module)
        self.assertIs(parsed.loc.module, module)
        # A node is printed with where it is written, not with all its
        # module's text.
        self.assertNotIn("struct", repr(parsed.loc))
        self.assertEqual(expect(parsed.definitions[0], ast.Struct).name, "A")

    def test_functions_and_externs(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            # Twice x.
            def double(x: i32): i32 = x * 2;
            for[T: Type]
            def apply(value: T): T = value;
            # Writes text.
            extern def print(text: string) from "snail_runtime__print_utf8";
            extern def sqrt(x: f64): f64 from "snail_runtime__sqrt";
            impl string {
                extern def len(self): usize from "string_len";
            }
            """)
        )
        double, apply, print_, sqrt = module.functions
        self.assertEqual(
            (double.comments, double.link_name, double.has_self),
            (("Twice x.",), None, False),
        )
        self.assertEqual(name_of(double.return_type), "i32")
        self.assertIsInstance(double.body, ast.BinaryExpr)
        self.assertEqual([f.name for f in apply.formals], ["T"])
        # An extern has a link name and no body, and answers unit when it
        # states no result type.
        self.assertEqual(
            (print_.comments, print_.link_name),
            (("Writes text.",), "snail_runtime__print_utf8"),
        )
        self.assertEqual((print_.return_type, print_.body), (None, None))
        self.assertEqual(name_of(sqrt.return_type), "f64")
        length = expect(module.definitions[0], ast.Impl).members[0]
        self.assertEqual((length.link_name, length.has_self), ("string_len", True))
        # Only a trait's method may leave out its body.
        self.assert_parse_error(
            "invalid-syntax",
            "def f(x: i32): i32;",
            "impl A { def f(self): i32; }",
            'extern def f: i32 from "f";',
            'extern def f(x: i32): i32 = x from "f";',
        )

    def test_consts(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            export { Main, tau, pair, }
            import { tables { powers, Table } geo.points { Point } }
            # A full turn.
            def tau: f64 = 6.28;
            def Main := struct {};
            impl Main {
                def one(): i32 = 1;
            }
            def main(): unit = ();
            def pair: Arr(i8, 2) = [1, -1];
            """)
        )
        tau, pair = module.constants
        self.assertEqual((tau.name, tau.comments), ("tau", ("A full turn.",)))
        # A module's items keep the order they are written in.
        self.assertEqual(
            [type(i).__name__ for i in module.items],
            ["Constant", "Struct", "Impl", "Def", "Constant"],
        )
        self.assertEqual(name_of(tau.type), "f64")
        self.assertEqual(expect(tau.value, ast.FloatExpr).value, 6.28)
        self.assertEqual(name_of(expect(pair.type, ast.CallExpr).callee), "Arr")
        self.assertEqual(len(expect(pair.value, ast.ArrayExpr).elements), 2)
        # A const is exported and imported by its name, as a type is.
        self.assertEqual(names(module.exports), ["Main", "tau", "pair"])
        self.assertTrue(module.exports_trailing_comma)
        tables, points = module.imports
        self.assertEqual(names(tables.names), ["powers", "Table"])
        self.assertEqual(
            (points.module, names(points.names)), ("geo.points", ["Point"])
        )
        self.assertEqual(
            parse_text("import { geo .\n# where\npoints { P } }").imports[0].module,
            "geo.points",
        )
        self.assert_parse_error(
            "invalid-syntax",
            "def tau = 6.28;",
            "def tau: f64;",
            "for[T: Type] def tau: f64 = 1.0;",
            "impl A { def tau: f64 = 6.28; }",
            "const tau: f64 = 6.28;",
            # `def` is reserved, so it names nothing.
            "def f(def: i32): unit = ();",
        )

    def test_trait_members(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            # Equal by value.
            def Eq := trait: PartialEq + Hash {
                # Whether the two are equal.
                def eq(self, other: Self): bool;
                def ne(self, other: Self): bool = !self.eq(other);
            };
            """)
        )
        trait = expect(module.definitions[0], ast.Trait)
        self.assertEqual(trait.comments, ("Equal by value.",))
        self.assertEqual(names(trait.supers), ["PartialEq", "Hash"])
        abstract, concrete = trait.members
        self.assertEqual(abstract.comments, ("Whether the two are equal.",))
        self.assertTrue(abstract.has_self)
        self.assertIsNone(abstract.body)
        self.assertIsInstance(concrete.body, ast.UnaryExpr)

    def test_impl_types_are_expressions(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            impl string {}
            impl &T: Eq {}
            impl Span(T): PartialEq {}
            impl { x: f32, y: f32 }: Named {}
            impl Box(T) { def get(self): T = self.value; }
            """)
        )
        own, box, span, record, generic = (
            expect(d, ast.Impl) for d in module.definitions
        )
        self.assertEqual((name_of(own.type), own.trait), ("string", None))
        self.assertEqual(expect(box.type, ast.UnaryExpr).operator, "&")
        self.assertEqual(name_of(expect(span.type, ast.CallExpr).callee), "Span")
        fields = expect(record.type, ast.RecordType).fields
        self.assertEqual([f.name for f in fields], ["x", "y"])
        # The brace after an impl's type opens its body: it constructs nothing.
        self.assertIsInstance(generic.type, ast.CallExpr)
        self.assertEqual([d.name for d in generic.members], ["get"])
        # A head is a name, a call of one, a box, parentheses or a record type.
        self.assert_parse_error(
            "invalid-syntax",
            "impl a.B {}",
            "impl F(x)(y) {}",
            "impl A: m.Eq {}",
            "def T := trait: a.B {};",
        )

    def test_a_comment_belongs_to_the_line_start_below_it(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            impl A {
                # Doubled.
                def f(): i32 = x; # Trails f, which starts its line.
                def g(): i32 =
                    # g's: a def's body goes on its line.
                    y;
            }

            # S's: a blank line between does not matter.

            def S := struct {
                # The count.
                n: i32,
            };
            def E := enum {
                # B's
                B,
            };
            # The end of the file is the module's.
            """)
        )
        impl, struct, enum = module.definitions
        f, g = expect(impl, ast.Impl).members
        self.assertEqual(f.comments, ("Doubled.", "Trails f, which starts its line."))
        self.assertEqual(expect(f.body, ast.NameExpr).comments, ())
        self.assertEqual(g.comments, ("g's: a def's body goes on its line.",))
        self.assertEqual(expect(g.body, ast.NameExpr).comments, ())
        struct = expect(struct, ast.Struct)
        self.assertEqual(
            struct.comments, ("S's: a blank line between does not matter.",)
        )
        self.assertEqual(struct.fields[0].comments, ("The count.",))
        self.assertEqual(expect(enum, ast.Enum).cases[0].comments, ("B's",))
        self.assertEqual(module.comments, ("The end of the file is the module's.",))

    def test_a_comment_in_a_body_belongs_to_the_line_it_is_above(self) -> None:
        block = expression(
            textwrap.dedent("""\
            {
                let y = if (c) {
                    # Above the only value of a block: the value's.
                    1
                } else {
                    # A block with a statement starts a line with each.
                    let z = 2;
                    z
                };
                match (y) {
                    # Above an arm, with no trailing comma: the statement's.
                    _ => f(y)
                };
                # The block's value.
                if (y == 1) { y }
                # Above its `else`: the if's too.
                else { y }
            }"""),
            ast.Block,
        )
        let, match_ = block.statements
        self.assertEqual(let.comments, ())
        if_ = expect(expect(let, ast.LetStatement).init, ast.IfExpr)
        self.assertEqual(
            expect(if_.consequence.value, ast.IntExpr).comments,
            ("Above the only value of a block: the value's.",),
        )
        alternative = expect(if_.alternative, ast.Block)
        self.assertEqual(
            alternative.statements[0].comments,
            ("A block with a statement starts a line with each.",),
        )
        self.assertEqual(
            match_.comments,
            ("Above an arm, with no trailing comma: the statement's.",),
        )
        self.assertEqual(expect(match_, ast.ExprStatement).expr.comments, ())
        self.assertEqual(
            expect(block.value, ast.IfExpr).comments,
            ("The block's value.", "Above its `else`: the if's too."),
        )

    def test_a_comment_in_a_record_is_not_a_field(self) -> None:
        record = expression("{ a = 1, # one\n b = 2 }", ast.RecordExpr)
        self.assertEqual([f.name for f in record.fields], ["a", "b"])
        (function,) = parse_text(
            "def f(r: { a: i32, # one\n b: i32 }): unit = ();"
        ).functions
        record_type = expect(function.params[0].type, ast.RecordType)
        self.assertEqual([f.name for f in record_type.fields], ["a", "b"])

    def test_empty_forms(self) -> None:
        self.assertEqual(parse_text("").definitions, ())
        self.assertEqual(expression("[]", ast.ArrayExpr).elements, ())
        self.assertIsNone(expression("()", ast.ParenExpr).value)
        # An empty block has no value, so it is unit; a record has a field.
        empty = expression("{}", ast.Block)
        self.assertEqual((empty.statements, empty.value), ((), None))
        # A module states only the clauses it uses, the export first.
        module = parse_text("export { A } import { m { B } } def A := struct {};")
        self.assertEqual((names(module.exports), len(module.imports)), (["A"], 1))
        self.assertEqual(parse_text("import { m { B } }").exports, ())
        self.assertEqual(parse_text("export {} import {}").imports, ())
        # What has nothing in it is written with its braces all the same.
        module = parse_text(
            "def Marker := struct {}; def Any := trait {};"
            " impl Marker: Any {} impl Marker {}"
        )
        marker, any_, with_trait, own = module.definitions
        self.assertEqual(expect(marker, ast.Struct).fields, ())
        self.assertEqual(expect(any_, ast.Trait).members, ())
        self.assertEqual(expect(with_trait, ast.Impl).members, ())
        self.assertIsNone(expect(own, ast.Impl).trait)
        self.assert_parse_error(
            "invalid-syntax",
            "import { m { B } } export { A }",
            "def Marker := struct;",
            "def Any := trait;",
            "impl Marker;",
            "impl Marker",
            # An enum has a case.
            "def E := enum {};",
        )

    #
    # Expressions
    #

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
        # A column is counted in bytes.
        self.assertEqual(written(literal), '"é\\n"')
        self.assertIs(literal.loc.module, node.loc.module)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mutate(literal, "value", "changed")
        # A format is split at its holes when it is parsed.
        format_ = expression(r'fmt("{{a}} {}\n{}", x, y.z(),)', ast.FmtExpr)
        self.assertEqual(format_.pieces, ("{a} ", "\n", ""))
        self.assertEqual(len(format_.arguments), 2)
        self.assertTrue(format_.trailing_comma)
        # A value follows it for each hole.
        self.assert_parse_error(
            "argument-count", in_def('fmt("{} {}", 1)'), in_def('fmt("none", 1)')
        )
        # A hole is `{}`, and any other brace is written twice.
        self.assert_parse_error(
            "invalid-format",
            *(
                in_def(f"fmt({literal}, 1)")
                for literal in ('"{x}"', '"{"', '"}"', '"{0}"', '"{} }"')
            ),
        )
        # Every escape a string has.
        escaped = expression(r'"\n\r\t\0\\\"\u{e9}\u{1F40C}"', ast.StringExpr)
        self.assertEqual(escaped.value, '\n\r\t\0\\"é🐌')
        # And no other, in a string or an extern's name.
        self.assert_parse_error(
            "invalid-escape",
            *(
                in_def(literal)
                for literal in (
                    r'"\q"',
                    r'"\x41"',
                    r'"\u00e9"',
                    r'"\u{D800}"',
                    r'"\u{110000}"',
                    r'"\N{BULLET}"',
                )
            ),
            r'def E := struct {}; impl E { extern def f() from "\x"; }',
        )
        # A float literal is finite, as a value and as a pattern.
        self.assert_parse_error(
            "literal-out-of-range",
            in_def("1e999"),
            "def f(x: f64): i32 = match (x) { -1e999 => 1, _ => 0 };",
        )
        # No type holds an int of more digits than u64's greatest value.
        self.assertEqual(expression("0" * 5000 + "1", ast.IntExpr).value, 1)
        self.assert_parse_error(
            "literal-out-of-range", in_def("1" * 5000), in_def("1" * 21)
        )

    def test_blocks_are_statements_then_a_value(self) -> None:
        node = expression("{ let x = 1; f(x); x + 1 }", ast.Block)
        let, call = node.statements
        let = expect(let, ast.LetStatement)
        self.assertEqual(expect(let.pattern, ast.BindPattern).name, "x")
        self.assertIsInstance(expect(call, ast.ExprStatement).expr, ast.CallExpr)
        self.assertEqual(expect(node.value, ast.BinaryExpr).operator, "+")
        # Each statement spans its own text, to its `;`.
        self.assertEqual(written(node), "{ let x = 1; f(x); x + 1 }")
        self.assertEqual([written(s) for s in node.statements], ["let x = 1;", "f(x);"])
        # A block with no value is unit; a block in a block is its value.
        ending = expression("{ let x = 1; f(x); }", ast.Block)
        self.assertEqual((len(ending.statements), ending.value), (2, None))
        inner = expect(expression("{ { 1 } }", ast.Block).value, ast.Block)
        self.assertEqual(expect(inner.value, ast.IntExpr).value, 1)
        # A let binds by a pattern: a struct's, or a record's with no type.
        point, record = (
            expect(expect(s, ast.LetStatement).pattern, ast.StructPattern)
            for s in expression(
                "{ let Point { x, y } = p; let { z } = r; x }", ast.Block
            ).statements
        )
        self.assertEqual(point.type, "Point")
        self.assertEqual((record.type, record.fields[0].name), (None, "z"))
        # A statement ends at its `;`, even one that ends at a brace.
        (statement,) = expression("{ if (c) { a }; b }", ast.Block).statements
        self.assertIsInstance(expect(statement, ast.ExprStatement).expr, ast.IfExpr)
        self.assert_parse_error(
            "invalid-syntax",
            in_def("{ if (c) { a } b }"),
            in_def("{ let x = 1 }"),
        )

    def test_operator_grouping(self) -> None:
        node = expression("{ let x = 1; 2 + 3 * 4; -x }", ast.Block)
        let, sum_ = node.statements
        self.assertEqual(
            expect(expect(let, ast.LetStatement).init, ast.IntExpr).value, 1
        )
        binary = expect(expect(sum_, ast.ExprStatement).expr, ast.BinaryExpr)
        self.assertEqual(binary.operator, "+")
        self.assertEqual(expect(binary.right, ast.BinaryExpr).operator, "*")
        self.assertEqual(expect(node.value, ast.UnaryExpr).operator, "-")

    def test_condition_variants(self) -> None:
        node = expression(
            "if (x) { x.run() } else if (true) { 1 } else { 2 }", ast.IfExpr
        )
        self.assertIsInstance(node.condition, ast.NameExpr)
        self.assertIsInstance(node.consequence.value, ast.MethodCallExpr)
        otherwise = expect(node.alternative, ast.IfExpr)
        self.assertIsInstance(otherwise.condition, ast.BoolExpr)
        self.assertIsInstance(otherwise.alternative, ast.Block)
        # Without `else`, the `if` is unit, and so must its block be.
        lone = expression("if (c) { f(); }", ast.IfExpr)
        self.assertIsNone(lone.alternative)
        self.assertIsNone(lone.consequence.value)
        self.assert_parse_error(
            "invalid-syntax",
            in_def("if (let x: T = value) { 1 } else { 2 }"),
            in_def("if c { 1 }"),
            in_def("if (c) 1 else 2"),
            in_def("if (c) { 1 } else 2"),
        )

    def test_calls_indices_and_records(self) -> None:
        node = expression(
            textwrap.dedent("""\
            Factory.make(
                T {
                    v = 1,
                },
                [
                    1,
                    2,
                ],
                {
                    x = true,
                },
            ).items[0]
            """),
            ast.IndexExpr,
        )
        call = expect(expect(node.receiver, ast.DotExpr).receiver, ast.MethodCallExpr)
        self.assertEqual((name_of(call.receiver), call.method), ("Factory", "make"))
        self.assertTrue(call.arguments_trailing_comma)
        constructor = expect(call.arguments[0], ast.ConstructionExpr)
        array = expect(call.arguments[1], ast.ArrayExpr)
        record = expect(call.arguments[2], ast.RecordExpr)
        self.assertEqual(name_of(constructor.type), "T")
        self.assertEqual(len(array.elements), 2)
        self.assertTrue(expect(record.fields[0].value, ast.BoolExpr).value)
        self.assertTrue(constructor.trailing_comma)
        self.assertTrue(array.trailing_comma)
        self.assertTrue(record.trailing_comma)
        self.assertFalse(expression("[1]", ast.ArrayExpr).trailing_comma)
        empty = expression("T {}", ast.ConstructionExpr)
        self.assertEqual((empty.fields, empty.trailing_comma), ((), False))
        # A dot with arguments calls a method, of a type or of a value; one
        # without reads a field or names a case.
        total = expression("Point.origin().area() + p.* + List.Nil", ast.BinaryExpr)
        left = expect(total.left, ast.BinaryExpr)
        area = expect(left.left, ast.MethodCallExpr)
        self.assertEqual(area.method, "area")
        self.assertEqual(expect(area.receiver, ast.MethodCallExpr).method, "origin")
        self.assertIsInstance(left.right, ast.DerefExpr)
        self.assertEqual(expect(total.right, ast.DotExpr).member, "Nil")

    def test_constructions_and_expected_cases(self) -> None:
        # A construction's type is the expression before its brace.
        box = expression("Box(i32) { value = 42 }", ast.ConstructionExpr)
        self.assertEqual(name_of(expect(box.type, ast.CallExpr).callee), "Box")
        cons = expression(
            "List(i32).Cons { head = 1, tail = &List.Nil }", ast.ConstructionExpr
        )
        case = expect(cons.type, ast.DotExpr)
        self.assertEqual(
            (case.member, [f.name for f in cons.fields]), ("Cons", ["head", "tail"])
        )
        self.assertIsInstance(case.receiver, ast.CallExpr)
        # `.Some { .. }` is a case of the enum its place expects.
        node = expression(
            "{ let first: Option(i32) = .Some { value = 1 }; .None }", ast.Block
        )
        (let,) = node.statements
        some = expect(expect(let, ast.LetStatement).init, ast.CaseExpr)
        self.assertEqual(
            (some.case, [f.name for f in some.fields]), ("Some", ["value"])
        )
        none = expect(node.value, ast.CaseExpr)
        self.assertEqual((none.case, none.fields), ("None", ()))
        # In a pattern too: a case named with its enum says which.
        match_ = expression(
            "match (v) { .Cons { head, tail = .Nil } => head, .Nil => 0,"
            " List.Nil => 1 }",
            ast.MatchExpr,
        )
        dotted, nil, named = (expect(a.pattern, ast.CasePattern) for a in match_.arms)
        self.assertEqual(
            (dotted.type, dotted.case, [f.name for f in dotted.fields]),
            (None, "Cons", ["head", "tail"]),
        )
        self.assertIsNone(dotted.fields[0].pattern)
        tail = expect(dotted.fields[1].pattern, ast.CasePattern)
        self.assertEqual((tail.type, tail.case), (None, "Nil"))
        self.assertEqual((nil.type, nil.case, nil.fields), (None, "Nil", ()))
        self.assertEqual((named.type, named.case), ("List", "Nil"))

    def test_conversions_and_let_annotations(self) -> None:
        node = expression("{ let x: i64 = i64(1); f32(x) }", ast.Block)
        (let,) = node.statements
        let = expect(let, ast.LetStatement)
        self.assertEqual(expect(let.pattern, ast.BindPattern).name, "x")
        self.assertEqual(name_of(let.type), "i64")
        # A conversion is a call of the type converted to.
        self.assertEqual(name_of(expect(let.init, ast.CallExpr).callee), "i64")
        self.assertEqual(name_of(expect(node.value, ast.CallExpr).callee), "f32")
        (bare,) = expression("{ let x = 1; x }", ast.Block).statements
        self.assertIsNone(expect(bare, ast.LetStatement).type)

    def test_enums_and_matches(self) -> None:
        module = parse_text(
            textwrap.dedent("""\
            # A list of values.
            def List(T: Type) := enum {
                Empty,
                Cons { head: T, tail: &List(T) },
            };
            def f(): List(i32) = match (List.Empty) {
                List.Cons { head = -1, tail } => (1 | 2),
                Point { x, y = () } => x,
                other => List(i32).Cons { head = 1, tail = &List.Empty },
            };
            """)
        )
        list_ = expect(module.definitions[0], ast.Enum)
        self.assertEqual(list_.comments, ("A list of values.",))
        self.assertEqual([f.name for f in list_.formals], ["T"])
        self.assertEqual([c.name for c in list_.cases], ["Empty", "Cons"])
        self.assertTrue(list_.cases_trailing_comma)
        self.assertEqual(list_.cases[0].fields, ())
        head_field, tail_field = list_.cases[1].fields
        self.assertEqual((head_field.name, tail_field.name), ("head", "tail"))
        self.assertEqual(expect(tail_field.type, ast.UnaryExpr).operator, "&")
        body = expect(module.functions[0].body, ast.MatchExpr)
        self.assertEqual(expect(body.value, ast.DotExpr).member, "Empty")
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
        self.assertEqual(point.type, "Point")
        self.assertIsNone(point.fields[0].pattern)
        self.assertIsInstance(point.fields[1].pattern, ast.LiteralPattern)
        self.assertEqual(expect(third.pattern, ast.BindPattern).name, "other")
        made = expect(third.body, ast.ConstructionExpr)
        self.assertEqual(
            (expect(made.type, ast.DotExpr).member, [f.name for f in made.fields]),
            ("Cons", ["head", "tail"]),
        )
        # A case holds named fields or nothing: no tuple, and no empty braces.
        self.assert_parse_error(
            "invalid-syntax",
            "def E := enum { A(i32) };",
            "def E := enum { A {} };",
            in_def(".A {}"),
            "def f(e: E): unit = match (e) { E.A(x) => () };",
            "def f(e: E): unit = match (e) { E.A {} => () };",
            "def f(e: E): unit = match (e) { .A {} => () };",
        )
        # `E.A` may be a struct with no fields, so `E.A {}` builds one.
        self.assertEqual(expression("E.A {}", ast.ConstructionExpr).fields, ())

    def test_closures_and_calls(self) -> None:
        node = expression("|f: Fn(i32) -> i32, x| f(x)(1) + (p.g)(2)", ast.LambdaExpr)
        f, x = node.params
        fn = expect(f.type, ast.FnType)
        self.assertEqual(names(fn.params), ["i32"])
        self.assertEqual(name_of(fn.result), "i32")
        self.assertIsNone(x.type)
        total = expect(node.body, ast.BinaryExpr)
        outer = expect(total.left, ast.CallExpr)
        self.assertIsInstance(outer.callee, ast.CallExpr)
        self.assertIsInstance(expect(total.right, ast.CallExpr).callee, ast.ParenExpr)
        self.assertEqual(expression("|| ()", ast.LambdaExpr).params, ())
        # A closure's type is an expression, as any type is.
        nested = expression("Fn(i32, &T) -> Fn() -> bool", ast.FnType)
        self.assertIsInstance(nested.params[1], ast.UnaryExpr)
        self.assertEqual(name_of(expect(nested.result, ast.FnType).result), "bool")

    def test_commas_end_match_arms(self) -> None:
        # An arm's body ends at a comma, even a closure's, which runs right.
        node = expression(
            "match (x) { 1 => if (c) { 2 } else { 3 }, 2 => { let y = 4; y },"
            " 3 => |z| z | 1, 4 => 5, _ => 6, }",
            ast.MatchExpr,
        )
        self.assertEqual((len(node.arms), node.trailing_comma), (5, True))
        self.assertIsInstance(node.arms[0].body, ast.IfExpr)
        self.assertIsInstance(node.arms[1].body, ast.Block)
        # A bar in an arm is bitwise or: it starts no arm.
        closure = expect(node.arms[2].body, ast.LambdaExpr)
        self.assertEqual(expect(closure.body, ast.BinaryExpr).operator, "|")
        self.assertIsInstance(node.arms[3].pattern, ast.LiteralPattern)
        self.assertIsInstance(node.arms[4].pattern, ast.WildcardPattern)
        self.assert_parse_error(
            "invalid-syntax",
            in_def("match (x) { 1 => 2, 3 }"),
            in_def("match (x) { 1 => 2 3 => 4 }"),
        )

    def test_precedence_is_the_shape_of_the_grammar(self) -> None:
        # Tighter levels nest inside looser ones; each level is left-associative.
        (statement,) = expression(
            "{ a or b and c == d + e * -f; g }", ast.Block
        ).statements
        or_ = expect(expect(statement, ast.ExprStatement).expr, ast.BinaryExpr)
        self.assertEqual(or_.operator, "or")
        and_ = expect(or_.right, ast.BinaryExpr)
        self.assertEqual(and_.operator, "and")
        eq = expect(and_.right, ast.BinaryExpr)
        add = expect(eq.right, ast.BinaryExpr)
        self.assertEqual(expect(add.right, ast.BinaryExpr).operator, "*")
        left = expect(expression("a - b - c", ast.BinaryExpr).left, ast.BinaryExpr)
        self.assertEqual(left.operator, "-")
        # `&` and `^` bind tighter than a comparison, and `&` tighter than `^`.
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
        # A closure runs as far right as it can, so it is no operand of an
        # operator; an `if`, which ends at its brace, is.
        right = expression("a + if (c) { x } else { y }", ast.BinaryExpr).right
        self.assertIsInstance(right, ast.IfExpr)
        right = expression("a + (|x| x)", ast.BinaryExpr).right
        self.assertIsInstance(right, ast.ParenExpr)
        self.assert_parse_error("invalid-syntax", in_def("a + |x| x"))

    def test_bitwise_or_binds_tighter_than_comparisons(self) -> None:
        # As in Rust: tighter than a comparison, `and` and `or`, looser than `^`.
        compared = expression("a | b == c", ast.BinaryExpr)
        self.assertEqual(compared.operator, "==")
        self.assertEqual(expect(compared.left, ast.BinaryExpr).operator, "|")
        compared = expression("a == b | c", ast.BinaryExpr)
        self.assertEqual(compared.operator, "==")
        self.assertEqual(expect(compared.right, ast.BinaryExpr).operator, "|")
        either = expression("a | b and c or d | e", ast.BinaryExpr)
        both = expect(either.left, ast.BinaryExpr)
        self.assertEqual((either.operator, both.operator), ("or", "and"))
        self.assertEqual(expect(both.left, ast.BinaryExpr).operator, "|")
        self.assertEqual(expect(either.right, ast.BinaryExpr).operator, "|")
        bits = expression("a | b ^ c & d", ast.BinaryExpr)
        xor = expect(bits.right, ast.BinaryExpr)
        self.assertEqual((bits.operator, xor.operator), ("|", "^"))
        self.assertEqual(expect(xor.right, ast.BinaryExpr).operator, "&")

    def test_nested_matches_need_no_parentheses(self) -> None:
        # A match ends at its brace, so one in an arm, any arm, is closed.
        node = expression(
            "match (a) { 1 => match (b) { _ => 4 }, _ => match (c) { _ => 5 } }",
            ast.MatchExpr,
        )
        self.assertEqual(
            [len(expect(a.body, ast.MatchExpr).arms) for a in node.arms], [1, 1]
        )

    def test_type_arguments_are_arguments(self) -> None:
        # `x.f < y` compares; a type is passed to a method as any value is.
        self.assertEqual(expression("x.f < y", ast.BinaryExpr).operator, "<")
        converted = expression("x.cast(u64)", ast.MethodCallExpr)
        self.assertEqual(
            (converted.method, names(converted.arguments)), ("cast", ["u64"])
        )
        made = expression("Span(i32).make(3, |i| i32(i * i))", ast.MethodCallExpr)
        self.assertEqual(names(expect(made.receiver, ast.CallExpr).arguments), ["i32"])

    def test_receivers_are_closed_forms(self) -> None:
        # An `if`, a `match` and a block end at their braces, so a method
        # may follow them.
        call = expression("if (c) { a } else { b }.f()", ast.MethodCallExpr)
        self.assertIsInstance(call.receiver, ast.IfExpr)
        call = expression("match (x) { _ => a }.f()", ast.MethodCallExpr)
        self.assertIsInstance(call.receiver, ast.MatchExpr)
        # A closure is open: the call is its body's, unless it is enclosed.
        closure = expression("|x| x.f()", ast.LambdaExpr)
        self.assertIsInstance(closure.body, ast.MethodCallExpr)
        call = expression("(|x| x).f()", ast.MethodCallExpr)
        self.assertIsInstance(call.receiver, ast.ParenExpr)

    #
    # Refusals
    #

    def test_declarations_are_the_whole_body_of_a_def(self) -> None:
        self.assert_parse_error(
            "invalid-syntax",
            in_def("{ let s = struct {}; s }"),
            in_def("g(trait {})"),
            "def x: i32 = { let s = enum { A }; 1 };",
            "def T := struct { x: struct { y: i32 } };",
        )

    def test_a_type_left_out_is_not_inferred_yet(self) -> None:
        # `:=` leaves the type out, which only a struct, an enum or a trait
        # may do for now.
        self.assert_parse_error(
            "inferred-result",
            "def f(x: i32) := x;",
            "def main() := ();",
            "impl A { def f(self) := 1; }",
            "def tau := 6.28;",
        )

    def test_the_old_spellings_are_gone(self) -> None:
        self.assert_parse_error(
            "invalid-syntax",
            "struct A",
            "struct A { x: Int32 }",
            "enum E = A | B",
            "trait I = def f(self) -> Int32",
            "impl A = def f() = 1",
            "for<T: Any> impl Box<T> = def get(self) = self",
            "def f() -> i32 = 1;",
            in_def("let x = 1 in x"),
            in_def("if x then 1 else 2"),
            in_def("match x with | 1 -> 2"),
            in_def("x.f::<i32>(y)"),
            # Equality is automatic: nothing is derived.
            "def S := struct {} derive(Eq);",
            "def S := struct { a: Arr<i32, 3> };",
            "def S := struct { a: [3]i32 };",
            "def S := struct { a: []i32 };",
        )

    def test_invalid_syntax_has_location(self) -> None:
        self.assert_parse_error(
            "invalid-syntax",
            in_def("{ let mut x = 1; x }"),
            in_def("{ x := 1; }"),
            in_def("[1,,]"),
            "def f(x): i32 = x;",
            "def A := struct { x };",
            "def A := struct extends B {};",
            "def I := trait { x: i32 };",
            "def A := struct { def f(): i32 = 1; };",
            "def A := struct with I {};",
            "impl A: {}",
            # A const parameter states its type, as a type parameter does.
            "def S(n) := struct {};",
            "for[n] impl A {}",
        )
        # The innermost error is reported: the line of the mistake, not the
        # def the parser gave up on, and a token it skipped by name.
        places = {
            "def f(): i32 = {\n    let x = 1\n    A.g(x)\n};\n": (2, "invalid syntax"),
            "def f(): i32 =\n    if (true) { 1 + * 2 } else { 3 };\n": (
                2,
                "unexpected *",
            ),
            "impl A {\n    def f(): i32 =\n        A.g(1;\n}\n": (3, "expected )"),
        }
        for text, (line, message) in places.items():
            with self.subTest(text=text), self.assertRaises(UserError) as raised:
                parse_text(text)
            self.assertEqual(raised.exception.loc.span.beg.line + 1, line)
            self.assertEqual(raised.exception.message, message)

    #
    # The grammar
    #

    def test_the_grammar_is_lr1(self) -> None:
        # Tree-sitter builds an LR(1) table. It refuses a grammar with a
        # conflict unless the grammar declares the conflict, and then parses
        # both ways at once, or settles it by a precedence. This grammar does
        # neither, so that it generates at all says one token of lookahead
        # decides every step; and no scanner outside the grammar reads input.
        generated = ROOT / "tree-sitter-snail" / "src"
        grammar = cast(
            dict[str, object], json.loads((generated / "grammar.json").read_text())
        )
        for declared in ("conflicts", "precedences", "externals"):
            with self.subTest(declared=declared):
                self.assertEqual(grammar[declared], [])
        settled = {"PREC", "PREC_LEFT", "PREC_RIGHT", "PREC_DYNAMIC"}
        self.assertEqual(rule_kinds(grammar["rules"]) & settled, set())

    def test_arrays_and_spans_are_written_as_calls(self) -> None:
        module = parse_text(
            "def S := struct { a: Arr(i32, 3), s: Span(Arr(&T, 2)), p: Pair(Span(T)) };"
        )
        a, s, p = (
            expect(f.type, ast.CallExpr)
            for f in expect(module.definitions[0], ast.Struct).fields
        )
        self.assertEqual(name_of(a.callee), "Arr")
        element, length = a.arguments
        self.assertEqual(name_of(element), "i32")
        self.assertEqual(expect(length, ast.IntExpr).value, 3)
        self.assertEqual(name_of(s.callee), "Span")
        (inner,) = s.arguments
        boxed, two = expect(inner, ast.CallExpr).arguments
        self.assertEqual(expect(boxed, ast.UnaryExpr).operator, "&")
        self.assertEqual(expect(two, ast.IntExpr).value, 2)
        (argument,) = p.arguments
        self.assertEqual(name_of(expect(argument, ast.CallExpr).callee), "Span")
        # A const parameter has a type, `usize`; a length is a number or such
        # a name, wherever an argument stands.
        module = parse_text(
            textwrap.dedent("""\
            def M(T: Type, rows: usize) := struct { cells: Arr(T, rows) };
            for[n: usize]
            impl Arr(i32, n) {
                def f(self): i32 = x.g(3, n);
            }
            """)
        )
        matrix, impl = module.definitions
        element, rows = expect(matrix, ast.Struct).formals
        self.assertEqual((element.name, element.type), ("T", None))
        self.assertEqual((rows.name, rows.bounds), ("rows", ()))
        self.assertEqual(name_of(rows.type), "usize")
        cells = expect(matrix, ast.Struct).fields[0].type
        self.assertEqual(names(expect(cells, ast.CallExpr).arguments), ["T", "rows"])
        impl = expect(impl, ast.Impl)
        self.assertEqual(
            (impl.formals[0].name, name_of(impl.formals[0].type)), ("n", "usize")
        )
        call = expect(impl.members[0].body, ast.MethodCallExpr)
        three, n = call.arguments
        self.assertEqual((expect(three, ast.IntExpr).value, name_of(n)), (3, "n"))

    #
    # Files and the command line
    #

    def test_a_source_is_read_with_its_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "m.snail"
            path.write_bytes(b"export { f }\r\ndef f(): i32 = 1;\r\n")
            entry = root / "main.snail"
            entry.write_text("import { m { f } }")
            loaded = parser.load(entry)
            module = next(m for m in loaded if m.loc.module.path == path)
            value = module.functions[0].body
            assert value is not None
            self.assertEqual(value.loc.span.beg.line, 1)
            self.assertEqual(value.loc.span.beg.column, 15)
            self.assertEqual(module.loc.module.text.encode(), path.read_bytes())

    def test_cli_takes_a_path_and_refuses_removed_options(self) -> None:
        # A program starts at its own main, so no entry is named.
        path = ROOT / "examples" / "fibonacci.snail"
        command = [sys.executable, "-m", "snail", "build", str(path)]
        entry = subprocess.run([*command, "Fibonacci"], capture_output=True, text=True)
        self.assertEqual(entry.returncode, 2)
        self.assertEqual(entry.stdout, "")
        self.assertIn("unrecognized arguments: Fibonacci", entry.stderr)
        for refused in (
            command[:-1],
            [*command, "--emit", "ast"],
            # Every build is for both targets; only `run` takes one.
            [*command, "--target", "browser"],
            [*command, "--runtime-wasm", "runtime.wasm"],
            [sys.executable, "-m", "snail", str(path)],
        ):
            with self.subTest(refused=refused[3:]):
                result = subprocess.run(refused, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)

    @unittest.skipUnless(HAS_TOOLS, "Binaryen and Node are required")
    def test_cli_output_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for parent in ("one", "two"):
                path = root / parent / "example.part.snail"
                path.parent.mkdir()
                path.write_text("def main(): unit = ();\n")
                digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
                command = [sys.executable, "-m", "snail", "build", str(path)]
                result = subprocess.run(
                    command, cwd=root, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                output = Path("build/snail") / f"example.part-{digest}"
                self.assertEqual(result.stdout.strip(), str(output / "main.mjs"))
                # A stage's file is the whole stem, `.part` too, and its suffix.
                suffixes = (".ast", ".hir", ".mir", ".lir", ".wat", ".wasm")
                stages = {f"example.part{s}" for s in suffixes}
                files = {p.name for p in (root / output).iterdir()}
                self.assertEqual(stages - files, set(), sorted(files))
                removed = subprocess.run(
                    [*command, "-o", "elsewhere"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(removed.returncode, 2)

    def test_example_and_cli(self) -> None:
        path = ROOT / "examples" / "fibonacci.snail"
        module = parser.parse(feedback.Module(path, path.read_bytes().decode("utf-8")))
        self.assertEqual(
            [f.name for f in module.functions], ["main", "fibonacci", "print"]
        )
        with tempfile.TemporaryDirectory() as directory:
            start = Path(directory) / "start.snail"
            start.write_text("def start(): unit = ();\n")
            command = [sys.executable, "-m", "snail", "build", str(start)]
            result = subprocess.run(
                command, cwd=directory, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("error[invalid-entry]", result.stderr)
            # The stages before the failure are written: every module of the
            # program, the entry's first, then the library's that it reaches.
            outputs = Path(directory) / "build/snail"
            (written,) = outputs.glob("*/start.ast")
            text = written.read_text()
            self.assertTrue(text.startswith("Module start.snail:"), text[:80])
            self.assertIn("prelude.snail", text)
            self.assertEqual(list(outputs.glob("*/start.lir")), [])
            bad = Path(directory) / "bad.snail"
            bad.write_text(in_def("["))
            result = subprocess.run(
                [sys.executable, "-m", "snail", "build", str(bad)],
                cwd=directory,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn(str(bad), result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    #
    # Helpers
    #

    def assert_parse_error(self, id_: feedback.ErrorId, *texts: str) -> None:
        """Each text is refused with the id, at a place in its own module."""
        for text in texts:
            with self.subTest(text=text):
                with self.assertRaises(UserError) as raised:
                    parse_text(text)
                self.assertEqual(raised.exception.id, id_)
                self.assertEqual(raised.exception.loc.module.path, Path("test.snail"))


#
# Test helpers
#


def expression[T: ast.Expr](text: str, cls: type[T]) -> T:
    (function,) = parse_text(in_def(text)).functions
    return expect(function.body, cls)


def in_def(body: str) -> str:
    """A function whose body is the expression."""
    return f"def f(): unit = {body};"


def written(node: tree.Node) -> str:
    """The text a node on one line is parsed from."""
    beg, end = node.loc.span.beg, node.loc.span.end
    assert beg.line == end.line
    line = node.loc.module.text.encode().split(b"\n")[beg.line]
    return line[beg.column : end.column].decode()


def names(nodes: tuple[ast.Expr, ...]) -> list[str]:
    return [name_of(n) for n in nodes]


def name_of(node: object) -> str:
    return expect(node, ast.NameExpr).name


def rule_kinds(node: object) -> set[str]:
    """Every kind of rule in a generated grammar's rules, or in one of them."""
    if isinstance(node, list):
        return set[str]().union(*(rule_kinds(n) for n in cast(list[object], node)))
    if not isinstance(node, dict):
        return set()
    rule = cast(dict[str, object], node)
    kind = rule.get("type")
    own = {kind} if isinstance(kind, str) else set[str]()
    return own.union(*(rule_kinds(n) for n in rule.values()))


def parse_text(text: str) -> ast.Module:
    return parser.parse(feedback.Module(Path("test.snail"), text))


def expect[T](value: object, cls: type[T]) -> T:
    assert isinstance(value, cls), (type(value), cls)
    return value


def mutate(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


ROOT = Path(__file__).resolve().parents[1]

parser = Parser()


if __name__ == "__main__":
    unittest.main()
