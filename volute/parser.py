"""Parse Volute source files and module graphs into immutable syntax trees."""

import re
from bisect import bisect_right
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import cast

import tree_sitter
import tree_sitter_volute

from . import ast, source, vocab
from .excepts import InternalError, UserError

__all__ = ["ParseError", "Parser", "prelude"]


#
# Public API
#


class ParseError(UserError):
    pass


@dataclass(frozen=True)
class Parser:
    """Reuse one Tree-sitter parser across source files and module graphs."""

    tree_sitter_parser: tree_sitter.Parser = field(
        default_factory=lambda: tree_sitter.Parser(
            tree_sitter.Language(tree_sitter_volute.language())
        )
    )

    def parse(self, file: source.File) -> ast.File:
        """Parse one supplied source file without performing file I/O."""
        data = file.text.encode("utf-8")
        root = self.tree_sitter_parser.parse(data).root_node
        notes = doc_comments(root)
        builder = Builder(file, data, notes, tuple(n.end_byte for n in notes))
        check_syntax(root, builder)
        result = builder.build(root)
        assert isinstance(result, ast.File)
        return result

    def parse_program(self, entry: Path, src_root: Path | None = None) -> ast.Program:
        """Parse the entry module, every module its imports reach, and the prelude."""
        root = Path.cwd() / "src" if src_root is None else src_root
        entry_name = entry_module_name(entry, root)
        if is_stdlib_module(entry_name):
            loc = self.read_file(entry, None).loc
            raise reserved_namespace_error(loc, entry_name)
        loaded = load_graph(self, root, entry_name, entry, initial=prelude())
        return ast.Program(entry_name, loaded)

    def program_from_file(self, name: str, file: ast.File) -> ast.Program:
        """Wrap an already-parsed entry file with the prelude."""
        if is_stdlib_module(name):
            raise reserved_namespace_error(file.loc, name)
        return ast.Program(name, {**prelude(), name: file})

    def read_file(self, path: Path, cause: ast.Import | None) -> ast.File:
        try:
            text = path.read_bytes().decode("utf-8")
        except FileNotFoundError:
            if cause is None:
                raise
            raise UserError(
                cause.loc, "missing-module", f"no module {cause.module} at {path}"
            ) from None
        return self.parse(source.File(path, text))


STDLIB_ROOT = Path(__file__).parent / "lib"
STDLIB_NAMESPACES = frozenset(("prelude", "std"))


def load_graph(
    parser: Parser,
    src_root: Path,
    entry_name: str,
    entry_path: Path,
    initial: Mapping[str, ast.File] | None = None,
) -> dict[str, ast.File]:
    loaded: dict[str, ast.File] = dict(initial) if initial is not None else {}
    pending: deque[tuple[str, Path, ast.Import | None]] = deque(
        [(entry_name, entry_path, None)]
    )
    while pending:
        name, path, cause = pending.popleft()
        if name in loaded:
            continue
        parsed = parser.read_file(path, cause)
        loaded[name] = parsed
        for imp in parsed.imports:
            target = resolve_module_path(imp.module, src_root)
            pending.append((imp.module, target, imp))
    return loaded


def entry_module_name(entry: Path, src_root: Path) -> str:
    try:
        relative = entry.resolve().relative_to(src_root.resolve())
    except ValueError:
        return "<entry>"
    return ".".join(relative.with_suffix("").parts)


def is_stdlib_module(name: str) -> bool:
    return name.split(".", 1)[0] in STDLIB_NAMESPACES


def reserved_namespace_error(loc: source.Loc, name: str) -> UserError:
    namespace = name.split(".", 1)[0]
    return UserError(
        loc,
        "duplicate-name",
        f"a module cannot be named {namespace}: that namespace is reserved"
        " for the standard library",
    )


def resolve_module_path(name: str, src_root: Path) -> Path:
    root = STDLIB_ROOT if is_stdlib_module(name) else src_root
    return root.joinpath(*name.split(".")).with_suffix(".volute")


@cache
def prelude() -> Mapping[str, ast.File]:
    return load_graph(
        Parser(),
        STDLIB_ROOT,
        "prelude",
        resolve_module_path("prelude", STDLIB_ROOT),
    )


#
# Syntax validation and AST construction
#


def doc_comments(root: tree_sitter.Node) -> tuple[tree_sitter.Node, ...]:
    """Every `#` comment in the tree, in source order."""
    found: list[tree_sitter.Node] = []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "comment":
            found.append(node)
        pending.extend(node.children)
    found.sort(key=lambda n: n.start_byte)
    return tuple(found)


def check_syntax(root: tree_sitter.Node, builder: Builder) -> None:
    """Raise a located error for the innermost invalid or missing node."""
    if not root.has_error:
        return
    for child in root.children:
        check_syntax(child, builder)
    if root.is_missing:
        message = f"expected {root.type}"
    elif root.is_error and not root.named_children:
        message = f"unexpected {builder.text(root)}"
    else:
        message = "invalid syntax"
    raise ParseError(builder.loc(root), "invalid-syntax", message)


@dataclass(frozen=True)
class Builder:
    """Build syntax nodes; `notes` holds every doc comment, in source order."""

    file: source.File
    data: bytes
    notes: tuple[tree_sitter.Node, ...]
    note_ends: tuple[int, ...]

    def build(self, node: tree_sitter.Node) -> ast.BaseNode:
        loc = self.loc(node)
        kind = node.type
        match kind:
            case "file":
                return ast.File(
                    loc=loc,
                    definitions=tuple(
                        cast(ast.Definition, self.build(n))
                        for n in node.children_by_field_name("definition")
                    ),
                    exports=tuple(
                        ast.Export(loc=self.loc(n), names=self.names(n))
                        for n in node.children_by_field_name("export")
                    ),
                    imports=tuple(
                        ast.Import(
                            loc=self.loc(g),
                            module=self.field_text(g, "module"),
                            names=self.names(g),
                        )
                        for n in node.children_by_field_name("import")
                        for g in n.children_by_field_name("group")
                    ),
                )
            case "struct":
                formals = node.child_by_field_name("formals")
                return ast.Struct(
                    loc=loc,
                    is_extern=node.child_by_field_name("extern") is not None,
                    formals=self.formals(formals),
                    formals_trailing_comma=self.trailing(formals),
                    docs=self.docs(node),
                    derives=self.derives(node),
                    name=self.field_text(node, "name"),
                    field_list=self.children(node, "field", ast.Field),
                    def_list=self.children(node, "def_list", ast.Def),
                )
            case "enum":
                formals = node.child_by_field_name("formals")
                return ast.Enum(
                    loc=loc,
                    formals=self.formals(formals),
                    formals_trailing_comma=self.trailing(formals),
                    docs=self.docs(node),
                    derives=self.derives(node),
                    name=self.field_text(node, "name"),
                    cases=self.children(node, "case", ast.EnumCase),
                    def_list=self.children(node, "def_list", ast.Def),
                )
            case "enum_case":
                return ast.EnumCase(
                    loc=loc,
                    name=self.field_text(node, "name"),
                    fields=self.children(node, "field", ast.Field),
                )
            case "trait":
                return ast.Trait(
                    loc=loc,
                    docs=self.docs(node),
                    name=self.field_text(node, "name"),
                    supers=self.types(node, "super"),
                    body=self.children(node, "body", ast.Def),
                )
            case "impl":
                formals = node.child_by_field_name("formals")
                return ast.Impl(
                    loc=loc,
                    formals=self.formals(formals),
                    formals_trailing_comma=self.trailing(formals),
                    docs=self.docs(node),
                    trait=self.optional_type(node, "trait"),
                    type=self.type(node, "type"),
                    def_list=self.children(node, "def_list", ast.Def),
                )
            case "formal":
                return ast.Formal(
                    loc=loc,
                    name=self.field_text(node, "name"),
                    bounds=self.types(node, "bound"),
                )
            case "field_decl":
                return ast.Field(
                    loc=loc,
                    docs=self.docs(node),
                    declaration=self.child(node, "declaration", ast.Param),
                )
            case "def" | "extern_def" | "abstract_def":
                formals = node.child_by_field_name("formals")
                params = self.required(node, "params")
                return ast.Def(
                    loc=loc,
                    link_name=(
                        self.string(self.field_text(node, "link_name"), loc)
                        if kind == "extern_def"
                        else None
                    ),
                    formals=self.formals(formals),
                    formals_trailing_comma=self.trailing(formals),
                    docs=self.docs(node),
                    name=self.field_text(node, "name"),
                    self_kind=self.self_kind(params),
                    noa=node.child_by_field_name("noa") is not None,
                    params=self.items(params, ast.Param),
                    params_trailing_comma=self.trailing(params),
                    return_type=self.optional_type(node, "return_type"),
                    body=self.optional_expr(node, "body"),
                )
            case "param":
                return ast.Param(
                    loc=loc,
                    name=self.field_text(node, "name"),
                    type=self.type(node, "type"),
                )
            case "int_expr":
                return ast.IntExpr(loc=loc, value=int(self.field_text(node, "value")))
            case "float_expr":
                return ast.FloatExpr(
                    loc=loc, value=float(self.field_text(node, "value"))
                )
            case "string_expr":
                return ast.StringExpr(
                    loc=loc, value=self.string(self.field_text(node, "value"), loc)
                )
            case "bool_expr":
                return ast.BoolExpr(
                    loc=loc, value=self.field_text(node, "value") == "true"
                )
            case "lid_expr":
                return ast.LidExpr(loc=loc, name=self.field_text(node, "name"))
            case "array_expr":
                return ast.ArrayExpr(
                    loc=loc,
                    elements=self.exprs(node, "element"),
                    trailing_comma=self.trailing(node),
                )
            case "record_expr":
                return ast.RecordExpr(
                    loc=loc,
                    fields=self.items(node, ast.RecordField),
                    trailing_comma=self.trailing(node),
                )
            case "record_field":
                return ast.RecordField(
                    loc=loc,
                    name=self.field_text(node, "name"),
                    value=self.expr(node, "value"),
                )
            case "paren_expr":
                return ast.ParenExpr(loc=loc, value=self.optional_expr(node, "value"))
            case "var_expr":
                return ast.VarExpr(
                    loc=loc,
                    pattern=self.pattern(node, "pattern"),
                    type=self.optional_type(node, "type"),
                    init=self.expr(node, "init"),
                    rest=self.expr(node, "rest"),
                )
            case "sequence_expr":
                return ast.SequenceExpr(
                    loc=loc,
                    first=self.expr(node, "first"),
                    rest=self.expr(node, "rest"),
                )
            case "assign_expr":
                return ast.AssignExpr(
                    loc=loc,
                    target=self.expr(node, "target"),
                    value=self.expr(node, "value"),
                )
            case "while_expr":
                return ast.LoopExpr(
                    loc=loc,
                    body=ast.IfExpr(
                        loc=loc,
                        condition=self.expr(node, "condition"),
                        consequence=self.expr(node, "body"),
                        alternative=ast.BreakExpr(loc=loc),
                    ),
                )
            case "loop_expr":
                return ast.LoopExpr(loc=loc, body=self.expr(node, "body"))
            case "break_expr":
                return ast.BreakExpr(loc=loc)
            case "continue_expr":
                return ast.ContinueExpr(loc=loc)
            case "if_expr":
                return ast.IfExpr(
                    loc=loc,
                    condition=self.expr(node, "condition"),
                    consequence=self.expr(node, "consequence"),
                    alternative=self.expr(node, "alternative"),
                )
            case "match_expr":
                return ast.MatchExpr(
                    loc=loc,
                    value=self.expr(node, "value"),
                    arms=self.children(node, "arm", ast.MatchArm),
                )
            case "match_arm":
                return ast.MatchArm(
                    loc=loc,
                    pattern=self.pattern(node, "pattern"),
                    body=self.expr(node, "body"),
                )
            case "case_expr":
                return ast.CaseExpr(
                    loc=loc,
                    type=self.child(node, "type", ast.IdType),
                    case=self.field_text(node, "case"),
                    fields=self.children(node, "field", ast.RecordField),
                    trailing_comma=self.trailing(node),
                )
            case "conversion_expr":
                return ast.ConversionExpr(
                    loc=loc,
                    type=self.child(node, "type", ast.PrimitiveType),
                    value=self.expr(node, "value"),
                )
            case "fmt_expr":
                fmt_node = self.required(node, "format")
                return ast.FmtExpr(
                    loc=loc,
                    pieces=self.format(self.text(fmt_node), self.loc(fmt_node)),
                    arguments=self.exprs(node, "argument"),
                    trailing_comma=self.trailing(node),
                )
            case "construction_expr":
                return ast.ConstructionExpr(
                    loc=loc,
                    type=self.child(node, "type", ast.IdType),
                    fields=self.children(node, "field", ast.RecordField),
                    trailing_comma=self.trailing(node),
                )
            case "method_call_expr":
                type_args = node.child_by_field_name("type_arguments")
                args = node.child_by_field_name("arguments")
                return ast.MethodCallExpr(
                    loc=loc,
                    type_arguments=self.type_items(type_args),
                    type_arguments_trailing_comma=self.trailing(type_args),
                    receiver=self.expr(node, "receiver"),
                    method=self.field_text(node, "method"),
                    arguments=self.expr_items(args),
                    arguments_trailing_comma=self.trailing(args),
                )
            case "static_method_call_expr":
                type_args = node.child_by_field_name("type_arguments")
                args = node.child_by_field_name("arguments")
                return ast.StaticMethodCallExpr(
                    loc=loc,
                    type_arguments=self.type_items(type_args),
                    type_arguments_trailing_comma=self.trailing(type_args),
                    receiver=self.child(node, "receiver", ast.IdType),
                    method=self.field_text(node, "method"),
                    arguments=self.expr_items(args),
                    arguments_trailing_comma=self.trailing(args),
                )
            case "index_expr":
                return ast.IndexExpr(
                    loc=loc,
                    receiver=self.expr(node, "receiver"),
                    index=self.expr(node, "index"),
                )
            case "dot_expr":
                return ast.DotExpr(
                    loc=loc,
                    receiver=self.expr(node, "receiver"),
                    member=self.field_text(node, "member"),
                )
            case "unary_expr":
                return ast.UnaryExpr(
                    loc=loc,
                    operator=cast(
                        vocab.UnaryOperator, self.field_text(node, "operator")
                    ),
                    operand=self.expr(node, "operand"),
                )
            case "binary_expr":
                return ast.BinaryExpr(
                    loc=loc,
                    left=self.expr(node, "left"),
                    operator=cast(
                        vocab.BinaryOperator, self.field_text(node, "operator")
                    ),
                    right=self.expr(node, "right"),
                )
            case "pattern":
                return self.build(node.named_children[0])
            case "hole":
                return ast.WildcardPattern(loc=loc)
            case "lid":
                return ast.BindPattern(loc=loc, name=self.text(node))
            case "literal_pattern":
                return ast.LiteralPattern(loc=loc, value=self.literal(node, loc))
            case "case_pattern":
                return ast.CasePattern(
                    loc=loc,
                    type=self.field_text(node, "type"),
                    case=self.field_text(node, "case"),
                    fields=self.children(node, "field", ast.FieldPattern),
                    trailing_comma=self.trailing(node),
                )
            case "struct_pattern" | "record_pattern":
                return ast.StructPattern(
                    loc=loc,
                    type=self.field_text(node, "type")
                    if kind == "struct_pattern"
                    else None,
                    fields=self.children(node, "field", ast.FieldPattern),
                    trailing_comma=self.trailing(node),
                )
            case "field_pattern":
                return ast.FieldPattern(
                    loc=loc,
                    name=self.field_text(node, "name"),
                    pattern=self.optional_pattern(node, "pattern"),
                )
            case "id_type" | "tid":
                args = node.child_by_field_name("arguments")
                return ast.IdType(
                    loc=loc,
                    name=(
                        self.field_text(node, "name")
                        if kind == "id_type"
                        else self.text(node)
                    ),
                    arguments=self.type_items(args),
                    arguments_trailing_comma=self.trailing(args),
                )
            case "primitive_type":
                return ast.PrimitiveType(
                    loc=loc, name=cast(vocab.PrimitiveType, self.text(node))
                )
            case "record_type":
                return ast.RecordType(
                    loc=loc,
                    fields=self.items(node, ast.Param),
                    trailing_comma=self.trailing(node),
                )
            case "array_type":
                length = node.child_by_field_name("length")
                return ast.ArrayType(
                    loc=loc,
                    element=self.type(node, "element"),
                    length=(
                        self.build_as(length, ast.Const) if length is not None else None
                    ),
                )
            case "ptr_type":
                return ast.PtrType(
                    loc=loc,
                    kind=PTR_KINDS[self.field_text(node, "kind")],
                    target=self.type(node, "target"),
                )
            case "const":
                return ast.Const(loc=loc, value=int(self.field_text(node, "value")))
            case _:
                raise InternalError(f"unexpected grammar node {kind!r}", loc)

    def literal(self, node: tree_sitter.Node, loc: source.Loc) -> ast.ExprNode:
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

    def string(self, text: str, loc: source.Loc) -> str:
        def decode(found: re.Match[str]) -> str:
            escape = found.group(1)
            if escape in ESCAPES:
                return ESCAPES[escape]
            code = int(escape[2:-1], 16) if len(escape) > 1 else -1
            if not (0 <= code < 0xD800 or 0xE000 <= code <= 0x10FFFF):
                raise ParseError(
                    loc, "invalid-escape", f"invalid string escape \\{escape}"
                )
            return chr(code)

        return ESCAPE.sub(decode, text[1:-1])

    def format(self, text: str, loc: source.Loc) -> tuple[str, ...]:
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

    def docs(self, node: tree_sitter.Node) -> tuple[str, ...]:
        """Contiguous `#` lines right before a definition, with no blank line between."""
        run: list[tree_sitter.Node] = []
        end = node.start_byte
        index = bisect_right(self.note_ends, end) - 1
        while index >= 0:
            doc = self.notes[index]
            gap = self.data[doc.end_byte : end]
            if gap.count(b"\n") > 1 or gap.strip() not in (b"", b"{", b","):
                break
            run.append(doc)
            end = doc.start_byte
            index -= 1
        return tuple(self.note(doc) for doc in reversed(run))

    def note(self, doc: tree_sitter.Node) -> str:
        return self.text(doc)[1:].removeprefix(" ")

    def derives(self, node: tree_sitter.Node) -> tuple[ast.IdType, ...]:
        return tuple(
            self.build_as(t, ast.IdType)
            for a in node.children_by_field_name("attribute")
            for t in a.children_by_field_name("trait")
        )

    def formals(self, node: tree_sitter.Node | None) -> tuple[ast.Formal, ...]:
        return self.children(node, "formal", ast.Formal) if node is not None else ()

    def names(self, node: tree_sitter.Node) -> tuple[str, ...]:
        return tuple(self.text(n) for n in node.children_by_field_name("name"))

    def required(self, node: tree_sitter.Node, name: str) -> tree_sitter.Node:
        found = node.child_by_field_name(name)
        assert found is not None, f"missing field {name!r} on {node.type!r}"
        return found

    def field_text(self, node: tree_sitter.Node, name: str) -> str:
        return self.text(self.required(node, name))

    def child[T: ast.BaseNode](
        self, node: tree_sitter.Node, name: str, cls: type[T]
    ) -> T:
        return self.build_as(self.required(node, name), cls)

    def children[T: ast.BaseNode](
        self, node: tree_sitter.Node, name: str, cls: type[T]
    ) -> tuple[T, ...]:
        return tuple(self.build_as(n, cls) for n in node.children_by_field_name(name))

    def items[T: ast.BaseNode](
        self, node: tree_sitter.Node | None, cls: type[T]
    ) -> tuple[T, ...]:
        return (
            tuple(
                self.build_as(child, cls)
                for child in node.named_children
                if not child.is_extra
            )
            if node is not None
            else ()
        )

    def optional_child[T: ast.BaseNode](
        self, node: tree_sitter.Node, name: str, cls: type[T]
    ) -> T | None:
        raw = node.child_by_field_name(name)
        return self.build_as(raw, cls) if raw else None

    def expr(self, node: tree_sitter.Node, name: str) -> ast.ExprNode:
        return cast(ast.ExprNode, self.child(node, name, ast.Expr))

    def optional_expr(self, node: tree_sitter.Node, name: str) -> ast.ExprNode | None:
        return cast(ast.ExprNode | None, self.optional_child(node, name, ast.Expr))

    def exprs(self, node: tree_sitter.Node, name: str) -> tuple[ast.ExprNode, ...]:
        return cast(tuple[ast.ExprNode, ...], self.children(node, name, ast.Expr))

    def expr_items(self, node: tree_sitter.Node | None) -> tuple[ast.ExprNode, ...]:
        return cast(tuple[ast.ExprNode, ...], self.items(node, ast.Expr))

    def type(self, node: tree_sitter.Node, name: str) -> ast.TypeNode:
        return cast(ast.TypeNode, self.child(node, name, ast.Type))

    def optional_type(self, node: tree_sitter.Node, name: str) -> ast.TypeNode | None:
        return cast(ast.TypeNode | None, self.optional_child(node, name, ast.Type))

    def types(self, node: tree_sitter.Node, name: str) -> tuple[ast.TypeNode, ...]:
        return cast(tuple[ast.TypeNode, ...], self.children(node, name, ast.Type))

    def type_items(self, node: tree_sitter.Node | None) -> tuple[ast.TypeNode, ...]:
        return cast(tuple[ast.TypeNode, ...], self.items(node, ast.Type))

    def pattern(self, node: tree_sitter.Node, name: str) -> ast.PatternNode:
        return cast(ast.PatternNode, self.child(node, name, ast.Pattern))

    def optional_pattern(
        self, node: tree_sitter.Node, name: str
    ) -> ast.PatternNode | None:
        return cast(
            ast.PatternNode | None, self.optional_child(node, name, ast.Pattern)
        )

    def build_as[T: ast.BaseNode](self, node: tree_sitter.Node, cls: type[T]) -> T:
        value = self.build(node)
        assert isinstance(value, cls), (type(value), cls)
        return value

    def loc(self, node: tree_sitter.Node) -> source.Loc:
        return source.Loc(
            self.file,
            source.Span(
                source.Cursor(
                    node.start_byte, node.start_point.row, node.start_point.column
                ),
                source.Cursor(node.end_byte, node.end_point.row, node.end_point.column),
            ),
        )

    @staticmethod
    def self_kind(params: tree_sitter.Node) -> vocab.SelfKind | None:
        if params.child_by_field_name("self") is None:
            return None
        kind = params.child_by_field_name("self_kind")
        return "value" if kind is None else SELF_KINDS[Builder.text(kind)]

    @staticmethod
    def trailing(node: tree_sitter.Node | None) -> bool:
        return (
            node is not None and node.child_by_field_name("trailing_comma") is not None
        )

    @staticmethod
    def text(node: tree_sitter.Node) -> str:
        assert node.text is not None
        return node.text.decode("utf-8")


#
# String escapes and formats
#


FORMAT = re.compile(r"(\{\{|\}\}|\{\})")
ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]{1,6}\}|.)")
ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "\\": "\\", '"': '"'}
PTR_KINDS: dict[str, vocab.PtrKind] = {"&": "strong", "^": "weak", "*": "raw"}
SELF_KINDS: dict[str, vocab.SelfKind] = {"&": "strong", "*": "raw"}
