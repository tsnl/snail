"""Parse Snail source into immutable syntax nodes, and read the modules a
program imports."""

import bisect
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import tree_sitter
import tree_sitter_snail

from . import ast, feedback, modules, tree, vocab
from .feedback import UserError

__all__ = ["Parser"]


#
# Public API
#


@dataclass(frozen=True)
class Parser:
    """One Tree-sitter parser for every module. An entry is read on every
    load, and every other module once."""

    tree_sitter_parser: tree_sitter.Parser = field(
        default_factory=lambda: tree_sitter.Parser(
            tree_sitter.Language(tree_sitter_snail.language())
        )
    )
    modules_by_path: dict[Path, ast.Module] = field(
        default_factory=dict[Path, ast.Module]
    )

    def load(self, entry: Path) -> tuple[ast.Module, ...]:
        """A program: its entry's module first, then the prelude and every
        module their imports reach."""
        root = entry.parent
        loaded = {entry: self.parse(read_source(entry, None))}
        pending: list[tuple[str, ast.Import | None]] = [(modules.PRELUDE, None)]
        pending.extend((i.module, i) for i in loaded[entry].imports)
        while pending:
            name, cause = pending.pop(0)
            path = modules.module_path(name, root)
            if path not in loaded:
                loaded[path] = self._read(path, cause)
                pending.extend((i.module, i) for i in loaded[path].imports)
        return tuple(loaded.values())

    def parse(self, module: feedback.Module) -> ast.Module:
        """Parse the supplied text without performing file I/O."""
        root = self.tree_sitter_parser.parse(module.text.encode("utf-8")).root_node
        if root.has_error:
            bad = innermost_error(root)
            raise UserError(
                node_loc(module, bad), "invalid-syntax", syntax_error_message(bad)
            )
        return Builder(module, place_comments(root)).build_module(root)

    def _read(self, path: Path, cause: ast.Import | None) -> ast.Module:
        if path not in self.modules_by_path:
            self.modules_by_path[path] = self.parse(read_source(path, cause))
        return self.modules_by_path[path]


#
# Reading a module
#


def read_source(path: Path, cause: ast.Import | None) -> feedback.Module:
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        if cause is None:
            raise
        message = f"no module {cause.module} at {path}"
        raise UserError(cause.loc, "missing-module", message) from None
    return feedback.Module(path, text)


#
# Syntax errors
#


def innermost_error(node: tree_sitter.Node) -> tree_sitter.Node:
    """The first invalid or missing node in one that has an error, the
    innermost: an error node may hold all the parser gave up on, a whole def,
    with a smaller one inside it nearer the mistake."""
    inner = next((child for child in node.children if child.has_error), None)
    return node if inner is None else innermost_error(inner)


def syntax_error_message(node: tree_sitter.Node) -> str:
    if node.is_missing:
        return f"expected {node.type}"
    if node.is_error and not node.named_children:
        # Nothing but tokens the parser had to skip.
        return f"unexpected {Builder.text(node)}"
    return "invalid syntax"


#
# Definitions
#


@dataclass(frozen=True)
class Builder:
    """Build syntax nodes; `comments` holds the lines of the comments above
    each node, by its id."""

    module: feedback.Module
    comments: dict[int, tuple[str, ...]]

    def build_module(self, node: tree_sitter.Node) -> ast.Module:
        export, imported = (node.child_by_field_name(n) for n in ("export", "import"))
        groups = () if imported is None else imported.children_by_field_name("group")
        items = node.children_by_field_name("definition")
        return ast.Module(
            loc=self.loc(node),
            comments=self.comments.get(node.id, ()),
            exports=() if export is None else self.located_names(export),
            exports_trailing_comma=(
                export is not None and written(export, "trailing_comma")
            ),
            imports=tuple(map(self.import_group, groups)),
            items=tuple(self.commented(n, self.item(n)) for n in items),
        )

    def item(self, node: tree_sitter.Node) -> ast.Item:
        """A def whose body is a struct, an enum or a trait declares it; one
        with no parameters is a const; any other is a function."""
        body = node.child_by_field_name("body")
        match node.type:
            case "impl":
                return self.impl(node)
            case _ if body is not None and declares(node, body):
                return self.declaration(node, body)
            case _ if node.child_by_field_name("params") is None:
                return self.constant(node)
            case _:
                return self.function(node)

    def declaration(
        self, node: tree_sitter.Node, body: tree_sitter.Node
    ) -> ast.Struct | ast.Enum | ast.Trait:
        match body.type:
            case "struct_expr":
                return self.struct(node, body)
            case "enum_expr":
                return self.enum(node, body)
            case _:
                return self.trait(node, body)

    def struct(self, node: tree_sitter.Node, body: tree_sitter.Node) -> ast.Struct:
        fields = body.children_by_field_name("field")
        return ast.Struct(
            loc=self.loc(node),
            name=self.name(node),
            formals=self.parameters_as_formals(node),
            formals_trailing_comma=self.params_trailing_comma(node),
            fields=tuple(map(self.struct_field, fields)),
            fields_trailing_comma=written(body, "trailing_comma"),
        )

    def enum(self, node: tree_sitter.Node, body: tree_sitter.Node) -> ast.Enum:
        cases = body.children_by_field_name("case")
        return ast.Enum(
            loc=self.loc(node),
            name=self.name(node),
            formals=self.parameters_as_formals(node),
            formals_trailing_comma=self.params_trailing_comma(node),
            cases=tuple(map(self.enum_case, cases)),
            cases_trailing_comma=written(body, "trailing_comma"),
        )

    def trait(self, node: tree_sitter.Node, body: tree_sitter.Node) -> ast.Trait:
        if written(node, "params") or written(node, "binders"):
            raise UserError(
                self.loc(node), "invalid-syntax", "a trait takes no parameters"
            )
        return ast.Trait(
            loc=self.loc(node),
            name=self.name(node),
            supers=tuple(map(self.expr, body.children_by_field_name("super"))),
            members=self.members(body, abstract=True),
        )

    def parameters_as_formals(self, node: tree_sitter.Node) -> tuple[ast.Formal, ...]:
        """A type's parameters, `def Box(T: Type)`: each is a formal."""
        if written(node, "binders"):
            message = f"a type's parameters are written in its parentheses: def {self.name(node)}(T: Type)"
            raise UserError(self.loc(node), "invalid-syntax", message)
        params = node.child_by_field_name("params")
        if params is None:
            return ()
        if params.child_by_field_name("self") is not None:
            raise UserError(self.loc(params), "invalid-syntax", "a type takes no self")
        return tuple(
            self.formal(p, (self.required(p, "type"),))
            for p in params.children_by_field_name("param")
        )

    def params_trailing_comma(self, node: tree_sitter.Node) -> bool:
        params = node.child_by_field_name("params")
        return params is not None and written(params, "trailing_comma")

    def binders(self, node: tree_sitter.Node) -> tuple[ast.Formal, ...]:
        binders = node.child_by_field_name("binders")
        if binders is None:
            return ()
        return tuple(
            self.formal(b, tuple(b.children_by_field_name("bound")))
            for b in binders.children_by_field_name("binder")
        )

    def binders_trailing_comma(self, node: tree_sitter.Node) -> bool:
        binders = node.child_by_field_name("binders")
        return binders is not None and written(binders, "trailing_comma")

    def formal(
        self, node: tree_sitter.Node, bounds: tuple[tree_sitter.Node, ...]
    ) -> ast.Formal:
        """`n: usize` is a const parameter, a value of a builtin type; any
        other is a type parameter and the traits it is bounded by."""
        loc, name = self.loc(node), self.name(node)
        built = tuple(map(self.expr, bounds))
        match built:
            case (ast.NameExpr(name=builtin) as type_,) if (
                builtin in vocab.PRIMITIVE_TYPES
            ):
                return ast.Formal(loc=loc, name=name, type=type_)
            case _:
                return ast.Formal(loc=loc, name=name, bounds=built)

    def struct_field(self, node: tree_sitter.Node) -> ast.Param:
        return self.commented(node, self.param(node))

    def enum_case(self, node: tree_sitter.Node) -> ast.EnumCase:
        fields = tuple(map(self.struct_field, node.children_by_field_name("field")))
        case = ast.EnumCase(
            loc=self.loc(node),
            name=self.name(node),
            fields=fields,
            trailing_comma=written(node, "trailing_comma"),
        )
        return self.commented(node, case)

    def constant(self, node: tree_sitter.Node) -> ast.Constant:
        """`def tau: f64 = 6.28;`: its type and its value are both written."""
        loc, type_, value = (
            self.loc(node),
            node.child_by_field_name("type"),
            node.child_by_field_name("body"),
        )
        if node.child_by_field_name("binders") is not None:
            raise UserError(loc, "invalid-syntax", "a const takes no parameters")
        if type_ is None:
            message = "state the type, def name: T = value; it is not inferred yet"
            raise UserError(loc, "inferred-result", message)
        if value is None:
            message = "a const has a value: def name: T = value;"
            raise UserError(loc, "invalid-syntax", message)
        return ast.Constant(
            loc=loc,
            name=self.name(node),
            type=self.expr(type_),
            value=self.expr(value),
        )

    def function(self, node: tree_sitter.Node) -> ast.Def:
        built = self.method(node, abstract=False)
        if built.has_self:
            message = "a function takes no self; a method is written in an impl"
            raise UserError(built.loc, "invalid-syntax", message)
        return built

    def impl(self, node: tree_sitter.Node) -> ast.Impl:
        trait = node.child_by_field_name("trait")
        return ast.Impl(
            loc=self.loc(node),
            formals=self.binders(node),
            formals_trailing_comma=self.binders_trailing_comma(node),
            type=self.expr(self.required(node, "type")),
            trait=None if trait is None else self.expr(trait),
            members=self.members(node, abstract=False),
        )

    def members(self, node: tree_sitter.Node, abstract: bool) -> tuple[ast.Def, ...]:
        """A trait's or an impl's methods, each with the comment above it."""
        return tuple(
            self.commented(m, self.method(m, abstract))
            for m in node.children_by_field_name("member")
        )

    def method(self, node: tree_sitter.Node, abstract: bool) -> ast.Def:
        """A def with its parameters. Only a trait's may leave out its body.
        Its result type is written: it is not inferred yet."""
        if node.type == "extern_def":
            return self.extern_def(node)
        loc, params = self.loc(node), node.child_by_field_name("params")
        result, body = (
            node.child_by_field_name("type"),
            node.child_by_field_name("body"),
        )
        if params is None:
            message = f"a method takes parameters: def {self.name(node)}(): T"
            raise UserError(loc, "invalid-syntax", message)
        if result is None:
            message = "state the result type, def f(..): T = ..; it is not inferred yet"
            raise UserError(loc, "inferred-result", message)
        if body is None and not abstract:
            message = "only a trait's method may leave out its body"
            raise UserError(loc, "invalid-syntax", message)
        return ast.Def(
            loc=loc,
            name=self.name(node),
            formals=self.binders(node),
            formals_trailing_comma=self.binders_trailing_comma(node),
            has_self=params.child_by_field_name("self") is not None,
            params=tuple(map(self.param, params.children_by_field_name("param"))),
            params_trailing_comma=written(params, "trailing_comma"),
            return_type=self.expr(result),
            body=None if body is None else self.expr(body),
        )

    def extern_def(self, node: tree_sitter.Node) -> ast.Def:
        params, result = self.required(node, "params"), node.child_by_field_name("type")
        link_name = self.required(node, "link_name")
        return ast.Def(
            loc=self.loc(node),
            name=self.name(node),
            link_name=self.string(self.text(link_name), self.loc(link_name)),
            has_self=params.child_by_field_name("self") is not None,
            params=tuple(map(self.param, params.children_by_field_name("param"))),
            params_trailing_comma=written(params, "trailing_comma"),
            return_type=None if result is None else self.expr(result),
        )

    def param(self, node: tree_sitter.Node) -> ast.Param:
        return ast.Param(
            loc=self.loc(node),
            name=self.name(node),
            type=self.expr(self.required(node, "type")),
        )

    def import_group(self, group: tree_sitter.Node) -> ast.Import:
        module = self.required(group, "module")
        built = ast.Import(
            loc=self.loc(group),
            module=".".join(
                self.text(n) for n in module.named_children if not n.is_extra
            ),
            names=self.located_names(group),
            trailing_comma=written(group, "trailing_comma"),
        )
        return self.commented(group, built)

    def commented[T: tree.Node](self, node: tree_sitter.Node, built: T) -> T:
        """A node with the lines of the comment above it, if one is."""
        lines = self.comments.get(node.id)
        return built if lines is None else replace(built, comments=lines)

    #
    # Expressions
    #

    def expr(self, node: tree_sitter.Node) -> ast.Expr:
        built = self.value(node) or self.control(node) or self.operation(node)
        if built is None:
            kind = node.type.removesuffix("_expr")
            whole = f"def Name := {kind} {{ .. }};"
            message = (
                f"{article(kind)} {kind} is the whole body of a def for now: {whole}"
            )
            raise UserError(self.loc(node), "invalid-syntax", message)
        return self.commented(node, built)

    def value(self, node: tree_sitter.Node) -> ast.Expr | None:
        """Literals, names, and what builds a value out of others."""
        loc = self.loc(node)
        match node.type:
            case "int_expr":
                value = self.int_literal(self.required(node, "value"))
                return ast.IntExpr(loc=loc, value=value)
            case "float_expr":
                value = self.float_literal(self.required(node, "value"))
                return ast.FloatExpr(loc=loc, value=value)
            case "string_expr":
                return ast.StringExpr(
                    loc=loc, value=self.string(self.field_text(node, "value"), loc)
                )
            case "bool_expr":
                return ast.BoolExpr(
                    loc=loc, value=self.field_text(node, "value") == "true"
                )
            case "name_expr":
                return ast.NameExpr(loc=loc, name=self.field_text(node, "name"))
            case "paren_expr":
                inner = node.child_by_field_name("value")
                return ast.ParenExpr(
                    loc=loc, value=None if inner is None else self.expr(inner)
                )
            case _:
                return self.aggregate(node)

    def aggregate(self, node: tree_sitter.Node) -> ast.Expr | None:
        """What builds a value out of others, and the types of such values."""
        loc, trailing_comma = self.loc(node), written(node, "trailing_comma")
        match node.type:
            case "array_expr":
                return ast.ArrayExpr(
                    loc=loc,
                    elements=self.exprs(node, "element"),
                    trailing_comma=trailing_comma,
                )
            case "record_expr":
                return ast.RecordExpr(
                    loc=loc,
                    fields=self.record_fields(node),
                    trailing_comma=trailing_comma,
                )
            case "record_type":
                params = node.children_by_field_name("field")
                return ast.RecordType(
                    loc=loc,
                    fields=tuple(map(self.param, params)),
                    trailing_comma=trailing_comma,
                )
            case "construction_expr":
                return ast.ConstructionExpr(
                    loc=loc,
                    type=self.expr(self.required(node, "type")),
                    fields=self.record_fields(node),
                    trailing_comma=trailing_comma,
                )
            case "expected_case_expr":
                return ast.CaseExpr(
                    loc=loc,
                    case=self.field_text(node, "case"),
                    fields=self.record_fields(node),
                    trailing_comma=trailing_comma,
                )
            case _:
                return self.function_value(node)

    def function_value(self, node: tree_sitter.Node) -> ast.Expr | None:
        """A closure, and the type of one."""
        loc, trailing_comma = self.loc(node), written(node, "trailing_comma")
        match node.type:
            case "lambda_expr":
                params = node.children_by_field_name("param")
                return ast.LambdaExpr(
                    loc=loc,
                    params=tuple(map(self.lambda_param, params)),
                    params_trailing_comma=trailing_comma,
                    body=self.expr(self.required(node, "body")),
                )
            case "fn_type":
                return ast.FnType(
                    loc=loc,
                    params=self.exprs(node, "param"),
                    params_trailing_comma=trailing_comma,
                    result=self.expr(self.required(node, "result")),
                )
            case _:
                return None

    def control(self, node: tree_sitter.Node) -> ast.Expr | None:
        loc = self.loc(node)
        match node.type:
            case "block":
                return self.block(node)
            case "if_expr":
                return self.if_expr(node)
            case "match_expr":
                arms = node.children_by_field_name("arm")
                return ast.MatchExpr(
                    loc=loc,
                    value=self.expr(self.required(node, "value")),
                    arms=tuple(map(self.match_arm, arms)),
                    trailing_comma=written(node, "trailing_comma"),
                )
            case _:
                return None

    def if_expr(self, node: tree_sitter.Node) -> ast.IfExpr:
        """`if (c) { a } else { b }`; an `else if` is an `if` in the else."""
        alternative = node.child_by_field_name("alternative")
        otherwise = None
        if alternative is not None:
            otherwise = (
                self.block(alternative)
                if alternative.type == "block"
                else self.if_expr(alternative)
            )
        return ast.IfExpr(
            loc=self.loc(node),
            condition=self.expr(self.required(node, "condition")),
            consequence=self.block(self.required(node, "consequence")),
            alternative=otherwise,
        )

    def block(self, node: tree_sitter.Node) -> ast.Block:
        """`{ let a = f(); g(a); a }`: statements, then the value."""
        value = node.child_by_field_name("value")
        statements = node.children_by_field_name("statement")
        return ast.Block(
            loc=self.loc(node),
            statements=tuple(map(self.statement, statements)),
            value=None if value is None else self.expr(value),
        )

    def statement(self, node: tree_sitter.Node) -> ast.LetStatement | ast.ExprStatement:
        if node.type == "expr_statement":
            built = ast.ExprStatement(
                loc=self.loc(node), expr=self.expr(self.required(node, "expr"))
            )
            return self.commented(node, built)
        annotation = node.child_by_field_name("type")
        let = ast.LetStatement(
            loc=self.loc(node),
            pattern=self.pattern(self.required(node, "pattern")),
            type=None if annotation is None else self.expr(annotation),
            init=self.expr(self.required(node, "init")),
        )
        return self.commented(node, let)

    def operation(self, node: tree_sitter.Node) -> ast.Expr | None:
        """Calls, reads out of a value, and operators."""
        loc = self.loc(node)
        match node.type:
            case "call_expr":
                arguments = self.required(node, "arguments")
                return ast.CallExpr(
                    loc=loc,
                    callee=self.expr(self.required(node, "callee")),
                    arguments=self.exprs(arguments, "argument"),
                    arguments_trailing_comma=written(arguments, "trailing_comma"),
                )
            case "fmt_expr":
                return self.fmt_expr(node)
            case "method_call_expr":
                arguments = self.required(node, "arguments")
                return ast.MethodCallExpr(
                    loc=loc,
                    receiver=self.expr(self.required(node, "receiver")),
                    method=self.field_text(node, "method"),
                    arguments=self.exprs(arguments, "argument"),
                    arguments_trailing_comma=written(arguments, "trailing_comma"),
                )
            case _:
                return self.read(node)

    def fmt_expr(self, node: tree_sitter.Node) -> ast.FmtExpr:
        """`fmt("a{}b{}c", x, y)`: a value follows the format for each hole."""
        loc, format_ = self.loc(node), self.required(node, "format")
        pieces = self.format(self.text(format_), self.loc(format_))
        holes, arguments = len(pieces) - 1, self.exprs(node, "argument")
        if len(arguments) != holes:
            message = f"this format holds {holes} values, but {len(arguments)} follow"
            raise UserError(loc, "argument-count", message)
        return ast.FmtExpr(
            loc=loc,
            pieces=pieces,
            arguments=arguments,
            trailing_comma=written(node, "trailing_comma"),
        )

    def read(self, node: tree_sitter.Node) -> ast.Expr | None:
        """Reads out of a value, and operators."""
        loc = self.loc(node)
        match node.type:
            case "index_expr":
                return ast.IndexExpr(
                    loc=loc,
                    receiver=self.expr(self.required(node, "receiver")),
                    index=self.expr(self.required(node, "index")),
                )
            case "dot_expr":
                return ast.DotExpr(
                    loc=loc,
                    receiver=self.expr(self.required(node, "receiver")),
                    member=self.field_text(node, "member"),
                )
            case "deref_expr":
                return ast.DerefExpr(
                    loc=loc, receiver=self.expr(self.required(node, "receiver"))
                )
            case "unary_expr":
                return ast.UnaryExpr(
                    loc=loc,
                    operator=cast(
                        vocab.UnaryOperator, self.field_text(node, "operator")
                    ),
                    operand=self.expr(self.required(node, "operand")),
                )
            case "binary_expr":
                return ast.BinaryExpr(
                    loc=loc,
                    left=self.expr(self.required(node, "left")),
                    operator=cast(
                        vocab.BinaryOperator, self.field_text(node, "operator")
                    ),
                    right=self.expr(self.required(node, "right")),
                )
            case _:
                return None

    def match_arm(self, node: tree_sitter.Node) -> ast.MatchArm:
        arm = ast.MatchArm(
            loc=self.loc(node),
            pattern=self.pattern(self.required(node, "pattern")),
            body=self.expr(self.required(node, "body")),
        )
        return self.commented(node, arm)

    def lambda_param(self, node: tree_sitter.Node) -> ast.LambdaParam:
        type_ = node.child_by_field_name("type")
        return ast.LambdaParam(
            loc=self.loc(node),
            name=self.name(node),
            type=None if type_ is None else self.expr(type_),
        )

    def record_fields(self, node: tree_sitter.Node) -> tuple[ast.RecordField, ...]:
        return tuple(
            ast.RecordField(
                loc=self.loc(f),
                name=self.name(f),
                value=self.expr(self.required(f, "value")),
            )
            for f in node.children_by_field_name("field")
        )

    def exprs(self, node: tree_sitter.Node, name: str) -> tuple[ast.Expr, ...]:
        return tuple(map(self.expr, node.children_by_field_name(name)))

    #
    # Patterns
    #

    def pattern(self, node: tree_sitter.Node) -> ast.Pattern:
        inner = next(n for n in node.named_children if not n.is_extra)
        loc = self.loc(inner)
        match inner.type:
            case "hole":
                return ast.WildcardPattern(loc=loc)
            case "identifier":
                return ast.BindPattern(loc=loc, name=self.text(inner))
            case "literal_pattern":
                return ast.LiteralPattern(loc=loc, value=self.literal(inner, loc))
            case "case_pattern":
                return ast.CasePattern(
                    loc=loc,
                    type=self.optional_text(inner, "type"),
                    case=self.field_text(inner, "case"),
                    fields=self.field_patterns(inner),
                    trailing_comma=written(inner, "trailing_comma"),
                )
            case _:
                return ast.StructPattern(
                    loc=loc,
                    type=self.optional_text(inner, "type"),
                    fields=self.field_patterns(inner),
                    trailing_comma=written(inner, "trailing_comma"),
                )

    def field_patterns(self, node: tree_sitter.Node) -> tuple[ast.FieldPattern, ...]:
        return tuple(
            ast.FieldPattern(
                loc=self.loc(f),
                name=self.name(f),
                pattern=self.optional_pattern(f.child_by_field_name("pattern")),
            )
            for f in node.children_by_field_name("field")
        )

    def optional_pattern(self, node: tree_sitter.Node | None) -> ast.Pattern | None:
        return None if node is None else self.pattern(node)

    def literal(self, node: tree_sitter.Node, loc: feedback.Loc) -> ast.Expr:
        """The expression a literal pattern compares with."""
        value = node.child_by_field_name("value")
        if value is None:
            return ast.ParenExpr(loc=loc)
        sign = -1 if node.child_by_field_name("negative") is not None else 1
        text = self.text(value)
        match value.type:
            case "int_literal":
                return ast.IntExpr(loc=loc, value=sign * self.int_literal(value))
            case "float_literal":
                return ast.FloatExpr(loc=loc, value=sign * self.float_literal(value))
            case "string_literal":
                return ast.StringExpr(loc=loc, value=self.string(text, loc))
            case _:
                return ast.BoolExpr(loc=loc, value=text == "true")

    #
    # Literals and text
    #

    def string(self, text: str, loc: feedback.Loc) -> str:
        """A string literal's value. Its escapes are `\\n`, `\\r`, `\\t`, `\\0`,
        `\\\\`, `\\"`, and `\\u{1F40C}` for the Unicode scalar value in the braces."""
        return ESCAPE.sub(lambda found: self.escaped(found.group(1), loc), text[1:-1])

    def escaped(self, escape: str, loc: feedback.Loc) -> str:
        """What an escape stands for, read without its backslash."""
        if escape.startswith("u{"):
            code = int(escape[2:-1], 16)
            if code < 0xD800 or 0xE000 <= code <= 0x10FFFF:
                return chr(code)
        elif escape in vocab.STRING_ESCAPES:
            return vocab.STRING_ESCAPES[escape]
        raise UserError(loc, "invalid-escape", f"invalid string escape \\{escape}")

    def int_literal(self, node: tree_sitter.Node) -> int:
        """An int literal's value: no type holds one of more digits than
        u64's greatest value."""
        digits = self.text(node).lstrip("0") or "0"
        if len(digits) > len(str(2**64 - 1)):
            message = "this literal is too large for any integer type"
            raise UserError(self.loc(node), "literal-out-of-range", message)
        return int(digits)

    def float_literal(self, node: tree_sitter.Node) -> float:
        """A float literal's value: no type holds one too large to be finite."""
        value = float(self.text(node))
        if not math.isfinite(value):
            message = "this literal is too large for any float type"
            raise UserError(self.loc(node), "literal-out-of-range", message)
        return value

    def format(self, text: str, loc: feedback.Loc) -> tuple[str, ...]:
        """The text around a format's holes: `{}` is a hole, and `{{` and `}}`
        are braces."""
        pieces = [""]
        for part in FORMAT.split(self.string(text, loc)):
            if part == "{}":
                pieces.append("")
            elif part in ("{{", "}}"):
                pieces[-1] += part[0]
            elif "{" in part or "}" in part:
                raise UserError(
                    loc,
                    "invalid-format",
                    "a format holds a value with `{}`; write `{{` or `}}` for a brace",
                )
            else:
                pieces[-1] += part
        return tuple(pieces)

    def located_names(self, node: tree_sitter.Node) -> tuple[ast.NameExpr, ...]:
        return tuple(
            ast.NameExpr(loc=self.loc(n), name=self.text(n))
            for n in node.children_by_field_name("name")
        )

    def name(self, node: tree_sitter.Node) -> str:
        return self.field_text(node, "name")

    def field_text(self, node: tree_sitter.Node, name: str) -> str:
        return self.text(self.required(node, name))

    def optional_text(self, node: tree_sitter.Node, name: str) -> str | None:
        found = node.child_by_field_name(name)
        return None if found is None else self.text(found)

    @staticmethod
    def required(node: tree_sitter.Node, name: str) -> tree_sitter.Node:
        found = node.child_by_field_name(name)
        assert found is not None, f"{node.type} has no {name}"
        return found

    def loc(self, node: tree_sitter.Node) -> feedback.Loc:
        return node_loc(self.module, node)

    @staticmethod
    def text(node: tree_sitter.Node) -> str:
        assert node.text is not None
        return node.text.decode("utf-8")


DECLARED = ("struct_expr", "enum_expr", "trait_expr")


def declares(node: tree_sitter.Node, body: tree_sitter.Node) -> bool:
    """Whether a def declares a type or a trait: `def Name := struct { .. };`.
    A former with a written type falls through, and is refused where it is
    built."""
    return body.type in DECLARED and node.child_by_field_name("type") is None


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def written(node: tree_sitter.Node, name: str) -> bool:
    return node.child_by_field_name(name) is not None


def node_loc(module: feedback.Module, node: tree_sitter.Node) -> feedback.Loc:
    beg, end = node.start_point, node.end_point
    return feedback.Loc(
        module,
        feedback.Span(
            feedback.Cursor(beg.row, beg.column),
            feedback.Cursor(end.row, end.column),
        ),
    )


#
# Comments
#


def place_comments(root: tree_sitter.Node) -> dict[int, tuple[str, ...]]:
    """The lines of each comment block, by the id of the node a formatter
    writes them above.

    A block before the first token, with a blank line after it, is the
    module's. Any other line of a block belongs to the innermost line start
    around the first token of its row, or of the next line with code when its
    row has none: so a trailing comment moves up above its line, and the lines
    below it go to the line below them. With no such token or line start, a
    line is the module's.
    """
    found = tuple(leaves(root))
    tokens = tuple(leaf for leaf in found if leaf.type != "comment")
    placed: dict[int, tuple[str, ...]] = {}
    for comment in (leaf for leaf in found if leaf.type == "comment"):
        end = comment.end_point.row
        for row, line in enumerate(comment_lines(comment), comment.start_point.row):
            owner = comment_owner(row, end, tokens) or root
            placed[owner.id] = (*placed.get(owner.id, ()), line)
    return placed


def comment_owner(
    row: int,
    end: int,
    tokens: tuple[tree_sitter.Node, ...],
) -> tree_sitter.Node | None:
    """The line start a comment line belongs to, or None for the module."""
    first = bisect.bisect_left(tokens, row, key=lambda token: token.start_point.row)
    if first == len(tokens):
        return None
    if first == 0 and tokens[0].start_point.row > end + 1:
        return None
    return line_start_around(tokens[first])


def line_start_around(token: tree_sitter.Node) -> tree_sitter.Node | None:
    """The innermost line start a token is in."""
    node, parent = token, token.parent
    while parent is not None:
        if starts_a_line(parent, part_of(parent, node)):
            return node
        node, parent = parent, parent.parent
    return None


def part_of(parent: tree_sitter.Node, child: tree_sitter.Node) -> str | None:
    """The field of its parent a child is, if it is one."""
    return parent.field_name_for_child(parent.children.index(child))


def starts_a_line(node: tree_sitter.Node, part: str | None) -> bool:
    """Whether a formatter starts a line with this part of a node: every
    definition, member and import group, every statement and the value of a
    block (a block of only a value starts one for a value over lines or below
    a comment), and each field, case or arm of a list written one item per
    line, with a trailing comma."""
    match node.type, part:
        case ("module", "definition") | ("impl" | "trait_expr", "member"):
            return True
        case ("import", "group"):
            return True
        case ("block", "statement" | "value"):
            return True
        case ("struct_expr" | "enum_case", "field") | ("enum_expr", "case"):
            return written(node, "trailing_comma")
        case ("match_expr", "arm"):
            return written(node, "trailing_comma")
        case _:
            return False


def leaves(node: tree_sitter.Node) -> Iterator[tree_sitter.Node]:
    if not node.children:
        yield node
    for child in node.children:
        yield from leaves(child)


def comment_lines(comment: tree_sitter.Node) -> tuple[str, ...]:
    """A block's lines, each without its `#` and the space after it."""
    lines = Builder.text(comment).split("\n")
    return tuple(line.strip().removeprefix("#").removeprefix(" ") for line in lines)


#
# String escapes and formats
#


FORMAT = re.compile(r"(\{\{|\}\}|\{\})")
ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]{1,6}\}|.)")
