"""Parse Snail source into immutable syntax nodes, and read the modules a
program imports."""

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import tree_sitter
import tree_sitter_snail

from . import ast, feedback, modules, vocab
from .excepts import UserError

__all__ = ["ParseError", "Parser"]


#
# Public API
#


class ParseError(UserError):
    pass


@dataclass(frozen=True)
class Parser:
    """One Tree-sitter parser for every module, and each module read from a
    path: a path is read once."""

    tree_sitter_parser: tree_sitter.Parser = field(
        default_factory=lambda: tree_sitter.Parser(
            tree_sitter.Language(tree_sitter_snail.language())
        )
    )
    modules_by_path: dict[Path, ast.Module] = field(
        default_factory=dict[Path, ast.Module]
    )

    def load(self, entry: feedback.Module) -> tuple[ast.Module, ...]:
        """A program: its entry's module first, then the prelude and every
        module their imports reach."""
        root = entry.path.parent
        loaded = {entry.path: self.parse(entry)}
        pending: list[tuple[str, ast.Import | None]] = [(modules.PRELUDE, None)]
        pending.extend((i.module, i) for i in loaded[entry.path].imports)
        while pending:
            name, cause = pending.pop(0)
            path = modules.module_path(name, root)
            if path not in loaded:
                loaded[path] = self._read(path, cause)
                pending.extend((i.module, i) for i in loaded[path].imports)
        return tuple(loaded.values())

    def is_type_identifier(self, text: str) -> bool:
        """Whether `text` is one type identifier, as the grammar reads a
        struct's name."""
        root = self.tree_sitter_parser.parse(f"struct {text}".encode()).root_node
        if root.has_error or root.named_child_count != 1:
            return False
        name = root.named_children[0].child_by_field_name("name")
        return name is not None and name.text == text.encode()

    def parse(self, module: feedback.Module) -> ast.Module:
        """Parse the supplied text without performing file I/O."""
        root = self.tree_sitter_parser.parse(module.text.encode("utf-8")).root_node
        builder = Builder(module, place_comments(root))
        check_syntax(root, builder)
        result = builder.build(root)
        if not isinstance(result, ast.Module):
            raise NotImplementedError()
        return result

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
# Syntax validation and AST construction
#


def check_syntax(root: tree_sitter.Node, builder: Builder) -> None:
    """Raise a located error for the first invalid or missing node.

    The innermost one is reported: an error node may hold all the parser gave
    up on, a whole def, with a smaller one inside it nearer the mistake.
    """
    if not root.has_error:
        return
    for child in root.children:
        check_syntax(child, builder)
    if root.is_missing:
        message = f"expected {root.type}"
    elif root.is_error and not root.named_children:
        # Nothing but tokens the parser had to skip.
        message = f"unexpected {builder.text(root)}"
    else:
        message = "invalid syntax"
    raise ParseError(builder.loc(root), "invalid-syntax", message)


@dataclass(frozen=True)
class Fields:
    """The fields of one Tree-sitter node, as text or as syntax nodes."""

    builder: Builder
    node: tree_sitter.Node

    @property
    def loc(self) -> feedback.Loc:
        return self.builder.loc(self.node)

    @property
    def kind(self) -> str:
        return self.node.type

    def own_text(self) -> str:
        return self.builder.text(self.node)

    def trailing_comma(self, name: str | None = None) -> bool:
        within = self.node if name is None else self.raw(name)
        return within is not None and written(within, "trailing_comma")

    def leading_bar(self) -> bool:
        return written(self.node, "leading_bar")

    def items[T: ast.BaseNode](self, name: str, cls: type[T]) -> tuple[T, ...]:
        """The named children of a field that holds a list, if it is there."""
        within = self.raw(name)
        return (
            () if within is None else Fields(self.builder, within).named_children(cls)
        )

    def named_children[T: ast.BaseNode](self, cls: type[T]) -> tuple[T, ...]:
        return tuple(
            self.builder.build_as(n, cls)
            for n in self.node.named_children
            if not n.is_extra
        )

    def raw(self, name: str) -> tree_sitter.Node | None:
        return self.node.child_by_field_name(name)

    def required(self, name: str) -> tree_sitter.Node:
        result = self.raw(name)
        if result is None:
            raise NotImplementedError()
        return result

    def text(self, name: str) -> str:
        return self.builder.text(self.required(name))

    def child[T: ast.BaseNode](self, name: str, cls: type[T]) -> T:
        return self.builder.build_as(self.required(name), cls)

    def optional_child[T: ast.BaseNode](self, name: str, cls: type[T]) -> T | None:
        value = self.raw(name)
        return self.builder.build_as(value, cls) if value is not None else None

    def children[T: ast.BaseNode](self, name: str, cls: type[T]) -> tuple[T, ...]:
        found = self.node.children_by_field_name(name)
        return tuple(self.builder.build_as(n, cls) for n in found)

    def formals(self) -> tuple[ast.Formal, ...]:
        written = self.raw("formals")
        if written is None:
            return ()
        found = written.children_by_field_name("formal")
        return tuple(self.builder.build_as(n, ast.Formal) for n in found)

    def derives(self) -> tuple[ast.IdType, ...]:
        return tuple(
            self.builder.build_as(trait, ast.IdType)
            for attribute in self.node.children_by_field_name("attribute")
            for trait in attribute.children_by_field_name("trait")
        )

    def derives_trailing_comma(self) -> bool:
        attributes = self.node.children_by_field_name("attribute")
        return any(written(a, "trailing_comma") for a in attributes)


@dataclass(frozen=True)
class Builder:
    """Build syntax nodes; `comments` holds the lines of the comments above
    each node, by its id."""

    module: feedback.Module
    comments: dict[int, tuple[str, ...]]

    def build(self, node: tree_sitter.Node) -> ast.BaseNode:
        built = self.build_node(node)
        comments = self.comments.get(node.id)
        return built if comments is None else replace(built, comments=comments)

    def build_node(self, node: tree_sitter.Node) -> ast.BaseNode:
        of, kind = Fields(self, node), node.type
        if kind.endswith("_expr") or kind in EXPRESSION_PARTS:
            return self.build_expr(of)
        if kind.endswith("_pattern") or kind in PATTERNS:
            return self.build_pattern(of)
        if kind.endswith("_type") or kind in TYPES:
            return self.build_type(of)
        return self.build_declaration(of)

    def build_declaration(self, of: Fields) -> ast.BaseNode:
        match of.kind:
            case "module":
                return self.build_module(of)
            case "constant":
                return ast.Constant(
                    loc=of.loc,
                    name=of.text("name"),
                    type=of.child("type", ast.Type),
                    value=of.child("value", ast.Expr),
                )
            case "struct":
                return ast.Struct(
                    loc=of.loc,
                    formals=of.formals(),
                    formals_trailing_comma=of.trailing_comma("formals"),
                    derives=of.derives(),
                    derives_trailing_comma=of.derives_trailing_comma(),
                    name=of.text("name"),
                    field_list=of.children("field", ast.Field),
                    field_list_trailing_comma=of.trailing_comma(),
                )
            case "enum":
                return ast.Enum(
                    loc=of.loc,
                    formals=of.formals(),
                    formals_trailing_comma=of.trailing_comma("formals"),
                    derives=of.derives(),
                    derives_trailing_comma=of.derives_trailing_comma(),
                    name=of.text("name"),
                    leading_bar=of.leading_bar(),
                    cases=of.children("case", ast.EnumCase),
                )
            case "enum_case":
                return ast.EnumCase(
                    loc=of.loc,
                    name=of.text("name"),
                    fields=of.children("field", ast.Field),
                    trailing_comma=of.trailing_comma(),
                )
            case "trait":
                return ast.Trait(
                    loc=of.loc,
                    name=of.text("name"),
                    supers=of.children("super", ast.Type),
                    body=of.children("body", ast.Def),
                )
            case "impl":
                return ast.Impl(
                    loc=of.loc,
                    formals=of.formals(),
                    formals_trailing_comma=of.trailing_comma("formals"),
                    trait=of.optional_child("trait", ast.Type),
                    type=of.child("type", ast.Type),
                    def_list=of.children("def_list", ast.Def),
                )
            case "formal":
                return ast.Formal(
                    loc=of.loc,
                    name=of.text("name"),
                    bounds=of.children("bound", ast.Type),
                    type=of.optional_child("type", ast.Type),
                )
            case "field_decl":
                return ast.Field(
                    loc=of.loc,
                    declaration=of.child("declaration", ast.Param),
                )
            case "def" | "extern_def" | "abstract_def":
                return self.build_def(of)
            case "param":
                return ast.Param(
                    loc=of.loc, name=of.text("name"), type=of.child("type", ast.Type)
                )
            case _:
                raise NotImplementedError()

    def build_expr(self, of: Fields) -> ast.BaseNode:
        built = (
            self.build_value(of) or self.build_control(of) or self.build_operation(of)
        )
        if built is None:
            raise NotImplementedError()
        return built

    def build_value(self, of: Fields) -> ast.BaseNode | None:
        """Literals, names, and what builds a value out of others."""
        match of.kind:
            case "case_expr":
                return ast.CaseExpr(
                    loc=of.loc,
                    type=of.child("type", ast.IdType),
                    case=of.text("case"),
                    fields=of.children("field", ast.RecordField),
                    trailing_comma=of.trailing_comma(),
                )
            case "int_expr":
                return ast.IntExpr(loc=of.loc, value=int(of.text("value")))
            case "float_expr":
                return ast.FloatExpr(loc=of.loc, value=float(of.text("value")))
            case "string_expr":
                return ast.StringExpr(
                    loc=of.loc, value=self.string(of.text("value"), of.loc)
                )
            case "bool_expr":
                return ast.BoolExpr(loc=of.loc, value=of.text("value") == "true")
            case "lid_expr":
                return ast.LidExpr(loc=of.loc, name=of.text("name"))
            case "array_expr":
                return ast.ArrayExpr(
                    loc=of.loc,
                    elements=of.children("element", ast.Expr),
                    trailing_comma=of.trailing_comma(),
                )
            case "record_expr":
                return ast.RecordExpr(
                    loc=of.loc,
                    fields=of.named_children(ast.RecordField),
                    trailing_comma=of.trailing_comma(),
                )
            case "record_field":
                return ast.RecordField(
                    loc=of.loc, name=of.text("name"), value=of.child("value", ast.Expr)
                )
            case "paren_expr":
                return ast.ParenExpr(
                    loc=of.loc, value=of.optional_child("value", ast.Expr)
                )
            case "lambda_expr":
                return ast.LambdaExpr(
                    loc=of.loc,
                    params=of.children("param", ast.LambdaParam),
                    params_trailing_comma=of.trailing_comma(),
                    body=of.child("body", ast.Expr),
                )
            case "lambda_param":
                return ast.LambdaParam(
                    loc=of.loc,
                    name=of.text("name"),
                    type=of.optional_child("type", ast.Type),
                )
            case "construction_expr":
                return ast.ConstructionExpr(
                    loc=of.loc,
                    type=of.child("type", ast.IdType),
                    fields=of.children("field", ast.RecordField),
                    trailing_comma=of.trailing_comma(),
                )
            case _:
                return None

    def build_control(self, of: Fields) -> ast.BaseNode | None:
        match of.kind:
            case "match_expr":
                return ast.MatchExpr(
                    loc=of.loc,
                    value=of.child("value", ast.Expr),
                    leading_bar=of.leading_bar(),
                    arms=of.children("arm", ast.MatchArm),
                )
            case "match_arm":
                return ast.MatchArm(
                    loc=of.loc,
                    pattern=of.child("pattern", ast.Pattern),
                    body=of.child("body", ast.Expr),
                )
            case "let_expr":
                return ast.LetExpr(
                    loc=of.loc,
                    pattern=of.child("pattern", ast.Pattern),
                    type=of.optional_child("type", ast.Type),
                    init=of.child("init", ast.Expr),
                    body=of.child("body", ast.Expr),
                )
            case "if_expr":
                return ast.IfExpr(
                    loc=of.loc,
                    condition=of.child("condition", ast.Expr),
                    consequence=of.child("consequence", ast.Expr),
                    alternative=of.child("alternative", ast.Expr),
                )
            case "sequence_expr":
                return ast.SequenceExpr(
                    loc=of.loc,
                    left=of.child("left", ast.Expr),
                    right=of.child("right", ast.Expr),
                )
            case _:
                return None

    def build_operation(self, of: Fields) -> ast.BaseNode | None:
        """Calls, reads out of a value, and operators."""
        match of.kind:
            case "call_expr":
                return ast.CallExpr(
                    loc=of.loc,
                    callee=of.child("callee", ast.Expr),
                    arguments=of.items("arguments", ast.Expr),
                    arguments_trailing_comma=of.trailing_comma("arguments"),
                )
            case "conversion_expr":
                return ast.ConversionExpr(
                    loc=of.loc,
                    type=of.child("type", ast.PrimitiveType),
                    value=of.child("value", ast.Expr),
                )
            case "fmt_expr":
                return ast.FmtExpr(
                    loc=of.loc,
                    pieces=self.format(
                        of.text("format"), self.loc(of.required("format"))
                    ),
                    arguments=of.children("argument", ast.Expr),
                    trailing_comma=of.trailing_comma(),
                )
            case "method_call_expr":
                return ast.MethodCallExpr(
                    loc=of.loc,
                    type_arguments=of.items("type_arguments", ast.Type),
                    type_arguments_trailing_comma=of.trailing_comma("type_arguments"),
                    receiver=of.child("receiver", ast.Expr),
                    method=of.text("method"),
                    arguments=of.items("arguments", ast.Expr),
                    arguments_trailing_comma=of.trailing_comma("arguments"),
                )
            case "static_method_call_expr":
                receiver = of.child("receiver", ast.Type)
                assert isinstance(
                    receiver, ast.IdType | ast.PrimitiveType | ast.ArrayType
                )
                return ast.StaticMethodCallExpr(
                    loc=of.loc,
                    type_arguments=of.items("type_arguments", ast.Type),
                    type_arguments_trailing_comma=of.trailing_comma("type_arguments"),
                    receiver=receiver,
                    method=of.text("method"),
                    arguments=of.items("arguments", ast.Expr),
                    arguments_trailing_comma=of.trailing_comma("arguments"),
                )
            case "index_expr":
                return ast.IndexExpr(
                    loc=of.loc,
                    receiver=of.child("receiver", ast.Expr),
                    index=of.child("index", ast.Expr),
                )
            case "dot_expr":
                return ast.DotExpr(
                    loc=of.loc,
                    receiver=of.child("receiver", ast.Expr),
                    member=of.text("member"),
                )
            case "deref_expr":
                return ast.DerefExpr(
                    loc=of.loc, receiver=of.child("receiver", ast.Expr)
                )
            case "unary_expr":
                return ast.UnaryExpr(
                    loc=of.loc,
                    operator=cast(vocab.UnaryOperator, of.text("operator")),
                    operand=of.child("operand", ast.Expr),
                )
            case "binary_expr":
                return ast.BinaryExpr(
                    loc=of.loc,
                    left=of.child("left", ast.Expr),
                    operator=cast(vocab.BinaryOperator, of.text("operator")),
                    right=of.child("right", ast.Expr),
                )
            case _:
                return None

    def build_pattern(self, of: Fields) -> ast.BaseNode:
        match of.kind:
            case "pattern":
                return self.build(of.node.named_children[0])
            case "hole":
                return ast.WildcardPattern(loc=of.loc)
            case "lid":
                return ast.BindPattern(loc=of.loc, name=of.own_text())
            case "literal_pattern":
                return ast.LiteralPattern(
                    loc=of.loc, value=self.literal(of.node, of.loc)
                )
            case "case_pattern":
                return ast.CasePattern(
                    loc=of.loc,
                    type=of.text("type"),
                    case=of.text("case"),
                    fields=of.children("field", ast.FieldPattern),
                    trailing_comma=of.trailing_comma(),
                )
            case "struct_pattern" | "record_pattern":
                return ast.StructPattern(
                    loc=of.loc,
                    type=of.text("type") if of.kind == "struct_pattern" else None,
                    fields=of.children("field", ast.FieldPattern),
                    trailing_comma=of.trailing_comma(),
                )
            case "field_pattern":
                return ast.FieldPattern(
                    loc=of.loc,
                    name=of.text("name"),
                    pattern=of.optional_child("pattern", ast.Pattern),
                )
            case _:
                raise NotImplementedError()

    def build_type(self, of: Fields) -> ast.BaseNode:
        match of.kind:
            case "fn_type":
                return ast.FnType(
                    loc=of.loc,
                    params=of.children("param", ast.Type),
                    params_trailing_comma=of.trailing_comma(),
                    result=of.child("result", ast.Type),
                )
            case "id_type" | "tid":
                return self.build_named_type(of)
            case "primitive_type":
                return ast.PrimitiveType(
                    loc=of.loc, name=cast(vocab.PrimitiveType, of.own_text())
                )
            case "record_type":
                return ast.RecordType(
                    loc=of.loc,
                    fields=of.named_children(ast.Param),
                    trailing_comma=of.trailing_comma(),
                )
            case "box_type":
                return ast.BoxType(loc=of.loc, element=of.child("element", ast.Type))
            case "const":
                written = of.text("value")
                return ast.Const(
                    loc=of.loc, value=int(written) if written.isdecimal() else written
                )
            case _:
                raise NotImplementedError()

    def build_module(self, of: Fields) -> ast.Module:
        children = of.node.named_children
        return ast.Module(
            loc=of.loc,
            exports=tuple(self.export(n) for n in children if n.type == "export"),
            imports=tuple(
                self.import_group(group)
                for n in children
                if n.type == "import"
                for group in n.children_by_field_name("group")
            ),
            items=tuple(
                self.item(n) for n in of.node.children_by_field_name("definition")
            ),
        )

    def item(
        self, node: tree_sitter.Node
    ) -> ast.Struct | ast.Enum | ast.Trait | ast.Impl | ast.Constant:
        built = self.build(node)
        assert isinstance(
            built, ast.Struct | ast.Enum | ast.Trait | ast.Impl | ast.Constant
        )
        return built

    def export(self, node: tree_sitter.Node) -> ast.Export:
        return ast.Export(
            loc=self.loc(node),
            names=self.names(node),
            trailing_comma=written(node, "trailing_comma"),
        )

    def import_group(self, group: tree_sitter.Node) -> ast.Import:
        module = group.child_by_field_name("module") or group
        return ast.Import(
            loc=self.loc(group),
            module=self.text(module),
            names=self.names(group),
            trailing_comma=written(group, "trailing_comma"),
        )

    def build_def(self, of: Fields) -> ast.Def:
        link_name = None
        if of.kind == "extern_def":
            link_name = self.string(of.text("link_name"), of.loc)
        return ast.Def(
            loc=of.loc,
            link_name=link_name,
            formals=of.formals(),
            formals_trailing_comma=of.trailing_comma("formals"),
            name=of.text("name"),
            has_self=of.required("params").child_by_field_name("self") is not None,
            params=of.items("params", ast.Param),
            params_trailing_comma=of.trailing_comma("params"),
            return_type=of.optional_child("return_type", ast.Type),
            body=of.optional_child("body", ast.Expr),
        )

    def build_named_type(self, of: Fields) -> ast.IdType | ast.ArrayType:
        name = of.text("name") if of.kind == "id_type" else of.own_text()
        arguments = of.items("arguments", ast.Type)
        trailing_comma = of.trailing_comma("arguments")
        if name in ("Arr", "Span"):
            return self.array_type(name, arguments, trailing_comma, of.loc)
        return ast.IdType(
            loc=of.loc,
            name=name,
            arguments=arguments,
            arguments_trailing_comma=trailing_comma,
        )

    def array_type(
        self,
        name: str,
        arguments: tuple[ast.Type, ...],
        trailing_comma: bool,
        loc: feedback.Loc,
    ) -> ast.ArrayType:
        """`Arr<T, n>`, an array of `n` values, or `Span<T>`, a view of any
        count. They are spelled as generic types and are builtin."""
        match name, arguments:
            case "Arr", (element, ast.Const() as length) if not isinstance(
                element, ast.Const
            ):
                return ast.ArrayType(
                    loc=loc,
                    element=element,
                    length=length,
                    arguments_trailing_comma=trailing_comma,
                )
            case "Span", (element,) if not isinstance(element, ast.Const):
                return ast.ArrayType(
                    loc=loc, element=element, arguments_trailing_comma=trailing_comma
                )
            case "Arr", _:
                takes = "an element type and a length, as in Arr<Int32, 3>"
            case _:
                takes = "an element type, as in Span<Int32>"
        raise ParseError(loc, "type-argument-count", f"{name} takes {takes}")

    def literal(self, node: tree_sitter.Node, loc: feedback.Loc) -> ast.Expr:
        """The expression a literal pattern compares with."""
        value = node.child_by_field_name("value")
        if value is None:
            return ast.ParenExpr(loc=loc)
        sign = -1 if node.child_by_field_name("negative") is not None else 1
        text = self.text(value)
        match value.type:
            case "int_literal":
                return ast.IntExpr(loc=loc, value=sign * int(text))
            case "float_literal":
                return ast.FloatExpr(loc=loc, value=sign * float(text))
            case "string_literal":
                return ast.StringExpr(loc=loc, value=self.string(text, loc))
            case _:
                return ast.BoolExpr(loc=loc, value=text == "true")

    def string(self, text: str, loc: feedback.Loc) -> str:
        """A string literal's value. Its escapes are `\\n`, `\\r`, `\\t`, `\\0`,
        `\\\\`, `\\"`, and `\\u{1F40C}` for the Unicode scalar value in the braces."""
        return ESCAPE.sub(lambda found: self.escaped(found.group(1), loc), text[1:-1])

    def escaped(self, escape: str, loc: feedback.Loc) -> str:
        if escape in vocab.STRING_ESCAPES:
            return vocab.STRING_ESCAPES[escape]
        code = int(escape[2:-1], 16) if len(escape) > 1 else -1
        if not (0 <= code < 0xD800 or 0xE000 <= code <= 0x10FFFF):
            raise ParseError(loc, "invalid-escape", f"invalid string escape \\{escape}")
        return chr(code)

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
                raise ParseError(
                    loc,
                    "invalid-format",
                    "a format holds a value with `{}`; write `{{` or `}}` for a brace",
                )
            else:
                pieces[-1] += part
        return tuple(pieces)

    def names(self, node: tree_sitter.Node) -> tuple[str, ...]:
        return tuple(self.text(n) for n in node.children_by_field_name("name"))

    def build_as[T: ast.BaseNode](self, node: tree_sitter.Node, cls: type[T]) -> T:
        value = self.build(node)
        if not isinstance(value, cls):
            raise NotImplementedError()
        return value

    def loc(self, node: tree_sitter.Node) -> feedback.Loc:
        return feedback.Loc(
            self.module,
            feedback.Span(
                feedback.Cursor(
                    node.start_byte, node.start_point.row, node.start_point.column
                ),
                feedback.Cursor(
                    node.end_byte, node.end_point.row, node.end_point.column
                ),
            ),
        )

    @staticmethod
    def text(node: tree_sitter.Node) -> str:
        assert node.text is not None
        return node.text.decode("utf-8")


#
# Comments
#


def place_comments(root: tree_sitter.Node) -> dict[int, tuple[str, ...]]:
    """The lines of each comment block, by the id of the node a formatter
    writes them above.

    A block before the first token, with a blank line after it, is the
    module's. Any other block belongs to the innermost line start around the
    first token of its line, or of the next line with code when the block has
    its lines to itself: so a trailing block moves up above its line. With no
    such token or line start, a block is the module's.
    """
    starts = line_starts(root)
    found = tuple(leaves(root))
    tokens = tuple(leaf for leaf in found if leaf.type != "comment")
    placed: dict[int, tuple[str, ...]] = {}
    for comment in (leaf for leaf in found if leaf.type == "comment"):
        owner = comment_owner(comment, tokens, starts) or root
        placed[owner.id] = placed.get(owner.id, ()) + comment_lines(comment)
    return placed


def comment_owner(
    comment: tree_sitter.Node,
    tokens: tuple[tree_sitter.Node, ...],
    starts: dict[int, tree_sitter.Node],
) -> tree_sitter.Node | None:
    """The line start a comment block belongs to, or None for the module."""
    row = comment.start_point.row
    first = bisect.bisect_left(tokens, row, key=lambda token: token.start_point.row)
    if first == len(tokens):
        return None
    if first == 0 and tokens[0].start_point.row > comment.end_point.row + 1:
        return None
    return line_start_around(tokens[first], starts)


def line_start_around(
    token: tree_sitter.Node, starts: dict[int, tree_sitter.Node]
) -> tree_sitter.Node | None:
    """The innermost line start a token is in, counting the bar or `else`
    written before one as its own."""
    leads = [
        lead
        for lead, node in starts.items()
        if lead <= token.start_byte < node.end_byte
    ]
    return starts[max(leads)] if leads else None


def line_starts(root: tree_sitter.Node) -> dict[int, tree_sitter.Node]:
    """What a formatter starts a line with, by the offset of its first token,
    and of the bar or `else` written before it."""
    starts: dict[int, tree_sitter.Node] = {}
    add_line_starts(root, False, starts)
    return starts


def add_line_starts(
    node: tree_sitter.Node, in_body: bool, starts: dict[int, tree_sitter.Node]
) -> None:
    before: tree_sitter.Node | None = None
    for index, child in enumerate(node.children):
        part = (node.type, node.field_name_for_child(index))
        if starts_a_line(node, part, in_body):
            starts.setdefault(child.start_byte, child)
            if before is not None and before.type in ("|", "else"):
                starts.setdefault(before.start_byte, child)
        before = before if child.is_extra else child
        child_in_body = part == ("def", "body") or (in_body and part in BODY_PARTS)
        add_line_starts(child, child_in_body, starts)


def starts_a_line(
    node: tree_sitter.Node, part: tuple[str, str | None], in_body: bool
) -> bool:
    """Whether a formatter starts a line with this part of a node. A list is
    written one item per line when it is written with a trailing comma, or with
    a bar before its first case."""
    match part:
        case ("module", "definition") | ("trait", "body") | ("impl", "def_list"):
            return True
        case ("def", "body"):
            return True
        case ("struct" | "enum_case", "field"):
            return written(node, "trailing_comma")
        case ("enum", "case") | ("match_expr", "arm"):
            return written(node, "leading_bar")
        case _:
            return in_body and part in BODY_PARTS


def leaves(node: tree_sitter.Node) -> Iterator[tree_sitter.Node]:
    if not node.children:
        yield node
    for child in node.children:
        yield from leaves(child)


def comment_lines(comment: tree_sitter.Node) -> tuple[str, ...]:
    """A block's lines, each without its `#` and the space after it."""
    lines = Builder.text(comment).splitlines()
    return tuple(line.strip().removeprefix("#").removeprefix(" ") for line in lines)


def written(node: tree_sitter.Node, name: str) -> bool:
    return node.child_by_field_name(name) is not None


# A body is laid out over lines of its own: a def's body, and these parts of a
# let, an if or a `;` that is itself a body.
BODY_PARTS = {
    ("let_expr", "body"),
    ("if_expr", "consequence"),
    ("if_expr", "alternative"),
    ("sequence_expr", "left"),
    ("sequence_expr", "right"),
}


#
# String escapes and formats
#


EXPRESSION_PARTS = ("match_arm", "record_field", "lambda_param")
PATTERNS = ("pattern", "hole", "lid")
TYPES = ("tid", "const")

FORMAT = re.compile(r"(\{\{|\}\}|\{\})")
ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]{1,6}\}|.)")
