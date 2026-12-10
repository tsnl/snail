"""Parse Volute source files and module graphs into desugared core ASTs."""

import re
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

__all__ = [
    "Parser",
    "check_syntax",
    "decode_format",
    "decode_string",
    "make_ts_parser",
    "node_loc",
    "node_text",
    "prelude",
    "select_arch",
]


#
# Public API
#


def make_ts_parser() -> tree_sitter.Parser:
    return tree_sitter.Parser(tree_sitter.Language(tree_sitter_volute.language()))


@dataclass(frozen=True)
class Parser:
    """Reuse one Tree-sitter parser across source files and module graphs."""

    tree_sitter_parser: tree_sitter.Parser = field(default_factory=make_ts_parser)
    config: vocab.BuildConfig = vocab.DEFAULT_CONFIG

    def parse(self, file: source.File) -> ast.File:
        """Parse one supplied source file into a desugared core `ast.File`."""
        data = file.text.encode("utf-8")
        root = self.tree_sitter_parser.parse(data).root_node
        check_syntax(root, file)
        return Builder(file, self.config).build_file(root)

    def parse_program(self, entry: Path, src_root: Path | None = None) -> ast.Program:
        """Parse the entry module, every module its imports reach, and the prelude."""
        root = Path.cwd() / "src" if src_root is None else src_root
        entry_name = entry_module_name(entry, root)
        if is_stdlib_module(entry_name):
            loc = self.read_file(entry, None).loc
            raise reserved_namespace_error(loc, entry_name)
        loaded = load_graph(self, root, entry_name, entry, initial=prelude(self.config))
        return ast.Program(entry_name, loaded, self.config)

    def program_from_file(self, name: str, file: ast.File) -> ast.Program:
        """Wrap an already-parsed entry file with the prelude."""
        if is_stdlib_module(name):
            raise reserved_namespace_error(file.loc, name)
        config = file.selected_for or self.config
        return ast.Program(name, {**prelude(config), name: file}, config)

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


@cache
def prelude(config: vocab.BuildConfig = vocab.DEFAULT_CONFIG) -> Mapping[str, ast.File]:
    return load_graph(
        Parser(config=config),
        STDLIB_ROOT,
        "prelude",
        resolve_module_path("prelude", STDLIB_ROOT),
    )


def select_arch(program: ast.Program, arch: vocab.Arch) -> ast.Program:
    """Reselect conditional source for callers choosing an arch at elaboration."""
    config = vocab.BuildConfig(program.config.host, arch, program.config.backend)
    parser = Parser(config=config)
    modules = {
        name: parser.parse(file.loc.source) if file.selected_for is not None else file
        for name, file in program.modules.items()
    }
    return ast.Program(program.entry, modules, config)


def check_syntax(root: tree_sitter.Node, file: source.File) -> None:
    """Raise a located error for the innermost invalid or missing node."""
    if not root.has_error:
        return
    for child in root.children:
        check_syntax(child, file)
    if root.is_missing:
        message = f"expected {root.type}"
    elif root.is_error and not root.named_children:
        message = f"unexpected {node_text(root)}"
    else:
        message = "invalid syntax"
    raise UserError(node_loc(file, root), "invalid-syntax", message)


def node_loc(file: source.File, node: tree_sitter.Node) -> source.Loc:
    return source.Loc(
        file,
        source.Span(
            source.Cursor(
                node.start_byte, node.start_point.row, node.start_point.column
            ),
            source.Cursor(node.end_byte, node.end_point.row, node.end_point.column),
        ),
    )


def node_text(node: tree_sitter.Node) -> str:
    assert node.text is not None
    return node.text.decode("utf-8")


def decode_string(text: str, loc: source.Loc) -> str:
    def decode(found: re.Match[str]) -> str:
        escape = found.group(1)
        if escape in ESCAPES:
            return ESCAPES[escape]
        code = int(escape[2:-1], 16) if len(escape) > 1 else -1
        if not (0 <= code < 0xD800 or 0xE000 <= code <= 0x10FFFF):
            raise UserError(loc, "invalid-escape", f"invalid string escape \\{escape}")
        return chr(code)

    return ESCAPE.sub(decode, text[1:-1])


def decode_format(text: str, loc: source.Loc) -> tuple[str, ...]:
    pieces = [""]
    for part in FORMAT.split(decode_string(text, loc)):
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


#
# Module graph loading
#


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


#
# CST -> Core AST builder with aggressive desugaring
#


@dataclass
class Builder:
    file: source.File
    config: vocab.BuildConfig
    selected_for: vocab.BuildConfig | None = None

    def loc(self, node: tree_sitter.Node) -> source.Loc:
        return node_loc(self.file, node)

    def build_file(self, root: tree_sitter.Node) -> ast.File:
        export_node = root.child_by_field_name("export")
        export = (
            ast.Export(loc=self.loc(export_node), names=self._names(export_node))
            if export_node is not None
            else None
        )
        imports = tuple(
            ast.Import(
                loc=self.loc(g),
                module=self._field_text(g, "module"),
                names=self._names(g),
            )
            for n in root.children_by_field_name("import")
            for g in n.children_by_field_name("group")
        )
        definitions: list[ast.Definition] = []
        for node in self.selected(root, "definition"):
            definitions.extend(self.build_definitions(node))
        return ast.File(
            loc=self.loc(root),
            export=export,
            imports=imports,
            definitions=tuple(definitions),
            selected_for=self.selected_for,
        )

    def selected(self, node: tree_sitter.Node, name: str) -> list[tree_sitter.Node]:
        return [
            child
            for child in node.children_by_field_name(name)
            if self._enabled(child.child_by_field_name("cfg"))
        ]

    def _enabled(self, cfg: tree_sitter.Node | None) -> bool:
        if cfg is None:
            return True
        self.selected_for = self.config
        matched = True
        seen: set[str] = set()
        for test in cfg.children_by_field_name("test"):
            key = self._field_text(test, "key")
            value = self._field_text(test, "value")
            if key in seen:
                raise UserError(
                    self.loc(test), "invalid-cfg", f"duplicate cfg key {key}"
                )
            seen.add(key)
            match key:
                case "host":
                    choices, actual = vocab.TARGETS, self.config.host
                case "arch":
                    choices, actual = vocab.ARCHES, self.config.arch
                case "backend":
                    choices, actual = vocab.BACKENDS, self.config.backend
                case _:
                    raise UserError(
                        self.loc(test), "invalid-cfg", f"unknown cfg key {key}"
                    )
            if value not in choices:
                raise UserError(
                    self.loc(test),
                    "invalid-cfg",
                    f"unknown {key} {value}, expected {' or '.join(choices)}",
                )
            matched &= value == actual
        return matched

    def build_definitions(self, node: tree_sitter.Node) -> list[ast.Definition]:
        loc = self.loc(node)
        match node.type:
            case "struct":
                is_extern = node.child_by_field_name("extern") is not None
                name = self._field_text(node, "name")
                formals = self._formals(node.child_by_field_name("formals"))
                fields = tuple(
                    self._field_param(f) for f in node.children_by_field_name("field")
                )
                cases = (
                    ()
                    if is_extern
                    else (ast.DataCase(loc=loc, name=None, fields=fields),)
                )
                data = ast.Data(
                    loc=loc,
                    name=name,
                    formals=formals,
                    is_extern=is_extern,
                    cases=cases,
                )
                return self._data_bundle(node, data)
            case "enum":
                name = self._field_text(node, "name")
                formals = self._formals(node.child_by_field_name("formals"))
                cases = tuple(
                    ast.DataCase(
                        loc=self.loc(c),
                        name=self._field_text(c, "name"),
                        fields=tuple(
                            self._field_param(f)
                            for f in c.children_by_field_name("field")
                        ),
                    )
                    for c in node.children_by_field_name("case")
                )
                data = ast.Data(loc=loc, name=name, formals=formals, cases=cases)
                return self._data_bundle(node, data)
            case "trait":
                return [
                    ast.Trait(
                        loc=loc,
                        name=self._field_text(node, "name"),
                        supers=tuple(
                            self.build_type(s)
                            for s in node.children_by_field_name("super")
                        ),
                        body=tuple(
                            self.build_def(d) for d in self.selected(node, "body")
                        ),
                    )
                ]
            case "impl":
                trait_node = node.child_by_field_name("trait")
                return [
                    ast.Impl(
                        loc=loc,
                        formals=self._formals(node.child_by_field_name("formals")),
                        type=self.build_type(self._required(node, "type")),
                        trait=(
                            self.build_type(trait_node)
                            if trait_node is not None
                            else None
                        ),
                        defs=tuple(
                            self.build_def(d) for d in self.selected(node, "def_list")
                        ),
                    )
                ]
            case _:
                raise InternalError(f"unexpected definition node {node.type!r}", loc)

    def _data_bundle(
        self, node: tree_sitter.Node, data: ast.Data
    ) -> list[ast.Definition]:
        out: list[ast.Definition] = [data]
        defs = tuple(self.build_def(d) for d in self.selected(node, "def_list"))
        if defs:
            target = ast.IdType(
                loc=data.loc,
                name=data.name,
                arguments=tuple(
                    ast.IdType(loc=f.loc, name=f.name) for f in data.formals
                ),
            )
            out.append(
                ast.Impl(
                    loc=data.loc,
                    formals=data.formals,
                    type=target,
                    trait=None,
                    defs=defs,
                )
            )
        derives = tuple(
            (self.loc(t), node_text(t))
            for a in node.children_by_field_name("attribute")
            for t in a.children_by_field_name("trait")
        )
        if data.is_extern and derives:
            raise UserError(
                derives[0][0],
                "not-derivable",
                f"extern struct {data.name} cannot derive traits",
            )
        for trait_loc, trait_name in derives:
            out.append(desugar_derive(data, trait_name, trait_loc))
        return out

    def build_def(self, node: tree_sitter.Node) -> ast.Def:
        loc = self.loc(node)
        kind = node.type
        params_node = self._required(node, "params")
        ret_node = node.child_by_field_name("return_type")
        body_node = node.child_by_field_name("body")
        return ast.Def(
            loc=loc,
            name=self._field_text(node, "name"),
            formals=self._formals(node.child_by_field_name("formals")),
            self_kind=self._self_kind(params_node),
            params=tuple(
                self._param(child)
                for child in params_node.named_children
                if not child.is_extra
            ),
            return_type=self.build_type(ret_node) if ret_node is not None else None,
            noa=node.child_by_field_name("noa") is not None,
            body=self.build_expr(body_node) if body_node is not None else None,
            link_name=(
                decode_string(self._field_text(node, "link_name"), loc)
                if kind in ("extern_def", "intrinsic_def")
                else None
            ),
            is_intrinsic=kind == "intrinsic_def",
        )

    def build_expr(self, node: tree_sitter.Node) -> ast.ExprNode:
        loc = self.loc(node)
        match node.type:
            case "int_expr":
                return ast.LiteralExpr(
                    loc=loc, value=int(self._field_text(node, "value"))
                )
            case "float_expr":
                return ast.LiteralExpr(
                    loc=loc, value=float(self._field_text(node, "value"))
                )
            case "string_expr":
                return ast.LiteralExpr(
                    loc=loc,
                    value=decode_string(self._field_text(node, "value"), loc),
                )
            case "bool_expr":
                return ast.LiteralExpr(
                    loc=loc, value=self._field_text(node, "value") == "true"
                )
            case "lid_expr":
                return ast.LidExpr(loc=loc, name=self._field_text(node, "name"))
            case "paren_expr":
                inner = node.child_by_field_name("value")
                if inner is None:
                    return ast.LiteralExpr(loc=loc, value=None)
                return self.build_expr(inner)
            case "var_expr":
                ty_node = node.child_by_field_name("type")
                return ast.VarExpr(
                    loc=loc,
                    pattern=self.build_pattern(self._required(node, "pattern")),
                    type=self.build_type(ty_node) if ty_node is not None else None,
                    init=self.build_expr(self._required(node, "init")),
                    rest=self.build_expr(self._required(node, "rest")),
                )
            case "sequence_expr":
                first = self.build_expr(self._required(node, "first"))
                rest = self.build_expr(self._required(node, "rest"))
                return ast.VarExpr(
                    loc=loc,
                    pattern=ast.WildcardPattern(loc=first.loc),
                    init=first,
                    rest=rest,
                )
            case "assign_expr":
                return ast.AssignExpr(
                    loc=loc,
                    target=self.build_expr(self._required(node, "target")),
                    value=self.build_expr(self._required(node, "value")),
                )
            case "if_expr":
                return desugar_if(
                    loc,
                    self.build_expr(self._required(node, "condition")),
                    self.build_expr(self._required(node, "consequence")),
                    self.build_expr(self._required(node, "alternative")),
                )
            case "while_expr":
                cond = self.build_expr(self._required(node, "condition"))
                body = self.build_expr(self._required(node, "body"))
                return ast.LoopExpr(
                    loc=loc,
                    body=desugar_if(
                        loc, cond, body, ast.JumpExpr(loc=loc, kind="break")
                    ),
                )
            case "loop_expr":
                return ast.LoopExpr(
                    loc=loc, body=self.build_expr(self._required(node, "body"))
                )
            case "break_expr":
                return ast.JumpExpr(loc=loc, kind="break")
            case "continue_expr":
                return ast.JumpExpr(loc=loc, kind="continue")
            case "match_expr":
                return ast.MatchExpr(
                    loc=loc,
                    value=self.build_expr(self._required(node, "value")),
                    arms=tuple(
                        ast.MatchArm(
                            loc=self.loc(arm),
                            pattern=self.build_pattern(self._required(arm, "pattern")),
                            body=self.build_expr(self._required(arm, "body")),
                        )
                        for arm in node.children_by_field_name("arm")
                    ),
                )
            case "array_expr":
                return ast.ArrayExpr(
                    loc=loc,
                    elements=tuple(
                        self.build_expr(e)
                        for e in node.children_by_field_name("element")
                    ),
                )
            case "construction_expr":
                return ast.BuildExpr(
                    loc=loc,
                    type=self._id_type(self._required(node, "type")),
                    case=None,
                    fields=self._field_inits(node),
                )
            case "case_expr":
                return ast.BuildExpr(
                    loc=loc,
                    type=self._id_type(self._required(node, "type")),
                    case=self._field_text(node, "case"),
                    fields=self._field_inits(node),
                )
            case "conversion_expr":
                ty_node = self._required(node, "type")
                prim = ast.PrimitiveType(
                    loc=self.loc(ty_node),
                    name=cast(vocab.PrimitiveType, node_text(ty_node)),
                )
                return ast.ConversionExpr(
                    loc=loc,
                    type=prim,
                    value=self.build_expr(self._required(node, "value")),
                )
            case "fmt_expr":
                fmt_node = self._required(node, "format")
                pieces = decode_format(node_text(fmt_node), self.loc(fmt_node))
                args = tuple(
                    self.build_expr(a) for a in node.children_by_field_name("argument")
                )
                return desugar_fmt(loc, pieces, args)
            case "include_str_expr":
                path_str = decode_string(self._field_text(node, "path"), loc)
                return ast.LiteralExpr(
                    loc=loc, value=load_included_str(self.file, path_str, loc)
                )
            case "index_expr":
                return ast.IndexExpr(
                    loc=loc,
                    receiver=self.build_expr(self._required(node, "receiver")),
                    index=self.build_expr(self._required(node, "index")),
                )
            case "dot_expr":
                return ast.DotExpr(
                    loc=loc,
                    receiver=self.build_expr(self._required(node, "receiver")),
                    member=self._field_text(node, "member"),
                )
            case "method_call_expr":
                return ast.MethodCallExpr(
                    loc=loc,
                    receiver=self.build_expr(self._required(node, "receiver")),
                    method=self._field_text(node, "method"),
                    type_arguments=self._type_list(
                        node.child_by_field_name("type_arguments")
                    ),
                    arguments=self._expr_list(node.child_by_field_name("arguments")),
                )
            case "static_method_call_expr":
                return ast.StaticMethodCallExpr(
                    loc=loc,
                    receiver=self._id_type(self._required(node, "receiver")),
                    method=self._field_text(node, "method"),
                    type_arguments=self._type_list(
                        node.child_by_field_name("type_arguments")
                    ),
                    arguments=self._expr_list(node.child_by_field_name("arguments")),
                )
            case "unary_expr":
                op = self._field_text(node, "operator")
                operand_node = self._required(node, "operand")
                if op == "&":
                    return ast.AddrOfExpr(
                        loc=loc, operand=self.build_expr(operand_node)
                    )
                if op == "*":
                    return ast.DerefExpr(loc=loc, operand=self.build_expr(operand_node))
                if op == "-" and operand_node.type == "int_expr":
                    return ast.LiteralExpr(
                        loc=loc, value=-int(self._field_text(operand_node, "value"))
                    )
                if op == "-" and operand_node.type == "float_expr":
                    return ast.LiteralExpr(
                        loc=loc, value=-float(self._field_text(operand_node, "value"))
                    )
                trait_name, method_name = vocab.UNARY_TRAITS[
                    cast(vocab.UnaryOperator, op)
                ]
                return ast.StaticMethodCallExpr(
                    loc=loc,
                    receiver=ast.IdType(loc=loc, name=trait_name),
                    method=method_name,
                    arguments=(self.build_expr(operand_node),),
                )
            case "binary_expr":
                op = self._field_text(node, "operator")
                left = self.build_expr(self._required(node, "left"))
                right = self.build_expr(self._required(node, "right"))
                if op == "and":
                    return desugar_and(loc, left, right)
                if op == "or":
                    return desugar_or(loc, left, right)
                trait_name, method_name = vocab.BINARY_TRAITS[
                    cast(vocab.BinaryOperator, op)
                ]
                return ast.StaticMethodCallExpr(
                    loc=loc,
                    receiver=ast.IdType(loc=loc, name=trait_name),
                    method=method_name,
                    arguments=(left, right),
                )
            case _:
                raise InternalError(f"unexpected expression node {node.type!r}", loc)

    def build_type(self, node: tree_sitter.Node) -> ast.TypeNode:
        loc = self.loc(node)
        match node.type:
            case "id_type" | "tid":
                return self._id_type(node)
            case "primitive_type":
                return ast.PrimitiveType(
                    loc=loc, name=cast(vocab.PrimitiveType, node_text(node))
                )
            case "array_type":
                element = self.build_type(self._required(node, "element"))
                length = node.child_by_field_name("length")
                if length is None:
                    return ast.SpanType(loc=loc, element=element)
                return ast.ArrayType(
                    loc=loc,
                    element=element,
                    length=int(self._field_text(length, "value")),
                )
            case "ptr_type":
                return ast.PtrType(
                    loc=loc,
                    kind=PTR_KINDS[self._field_text(node, "kind")],
                    target=self.build_type(self._required(node, "target")),
                )
            case _:
                raise InternalError(f"unexpected type node {node.type!r}", loc)

    def build_pattern(self, node: tree_sitter.Node) -> ast.PatternNode:
        if node.type == "pattern":
            return self.build_pattern(node.named_children[0])
        loc = self.loc(node)
        match node.type:
            case "hole":
                return ast.WildcardPattern(loc=loc)
            case "lid":
                return ast.BindPattern(loc=loc, name=node_text(node))
            case "literal_pattern":
                return ast.LiteralPattern(loc=loc, value=self._literal_value(node, loc))
            case "case_pattern":
                return ast.NominalPattern(
                    loc=loc,
                    type=self._field_text(node, "type"),
                    case=self._field_text(node, "case"),
                    fields=self._field_patterns(node),
                )
            case "struct_pattern":
                return ast.NominalPattern(
                    loc=loc,
                    type=self._field_text(node, "type"),
                    case=None,
                    fields=self._field_patterns(node),
                )
            case _:
                raise InternalError(f"unexpected pattern node {node.type!r}", loc)

    def _literal_value(
        self, node: tree_sitter.Node, loc: source.Loc
    ) -> ast.LiteralValue:
        value = node.child_by_field_name("value")
        if value is None:
            return None
        sign = -1 if node.child_by_field_name("negative") is not None else 1
        text = node_text(value)
        match value.type:
            case "int_literal":
                return sign * int(text)
            case "float_literal":
                return sign * float(text)
            case "string_literal":
                return decode_string(text, loc)
            case _:
                return text == "true"

    def _id_type(self, node: tree_sitter.Node) -> ast.IdType:
        loc = self.loc(node)
        if node.type == "tid":
            return ast.IdType(loc=loc, name=node_text(node))
        return ast.IdType(
            loc=loc,
            name=self._field_text(node, "name"),
            arguments=self._type_list(node.child_by_field_name("arguments")),
        )

    def _formals(self, node: tree_sitter.Node | None) -> tuple[ast.Formal, ...]:
        if node is None:
            return ()
        return tuple(
            ast.Formal(
                loc=self.loc(f),
                name=self._field_text(f, "name"),
                bounds=tuple(
                    self.build_type(b) for b in f.children_by_field_name("bound")
                ),
            )
            for f in node.children_by_field_name("formal")
        )

    def _field_param(self, node: tree_sitter.Node) -> ast.Param:
        return self._param(self._required(node, "declaration"))

    def _param(self, node: tree_sitter.Node) -> ast.Param:
        return ast.Param(
            loc=self.loc(node),
            name=self._field_text(node, "name"),
            type=self.build_type(self._required(node, "type")),
        )

    def _field_inits(self, node: tree_sitter.Node) -> tuple[ast.FieldInit, ...]:
        return tuple(
            ast.FieldInit(
                loc=self.loc(f),
                name=self._field_text(f, "name"),
                value=self.build_expr(self._required(f, "value")),
            )
            for f in node.children_by_field_name("field")
        )

    def _field_patterns(self, node: tree_sitter.Node) -> tuple[ast.FieldPattern, ...]:
        out: list[ast.FieldPattern] = []
        for f in node.children_by_field_name("field"):
            f_loc = self.loc(f)
            name = self._field_text(f, "name")
            inner = f.child_by_field_name("pattern")
            pat: ast.PatternNode = (
                self.build_pattern(inner)
                if inner is not None
                else ast.BindPattern(loc=f_loc, name=name)
            )
            out.append(ast.FieldPattern(loc=f_loc, name=name, pattern=pat))
        return tuple(out)

    def _type_list(self, node: tree_sitter.Node | None) -> tuple[ast.TypeNode, ...]:
        if node is None:
            return ()
        return tuple(self.build_type(c) for c in node.named_children if not c.is_extra)

    def _expr_list(self, node: tree_sitter.Node | None) -> tuple[ast.ExprNode, ...]:
        if node is None:
            return ()
        return tuple(self.build_expr(c) for c in node.named_children if not c.is_extra)

    def _names(self, node: tree_sitter.Node) -> tuple[str, ...]:
        return tuple(node_text(n) for n in node.children_by_field_name("name"))

    def _required(self, node: tree_sitter.Node, name: str) -> tree_sitter.Node:
        found = node.child_by_field_name(name)
        assert found is not None, f"missing field {name!r} on {node.type!r}"
        return found

    def _field_text(self, node: tree_sitter.Node, name: str) -> str:
        return node_text(self._required(node, name))

    @staticmethod
    def _self_kind(params: tree_sitter.Node) -> vocab.SelfKind | None:
        if params.child_by_field_name("self") is None:
            return None
        kind = params.child_by_field_name("self_kind")
        return "value" if kind is None else SELF_KINDS[node_text(kind)]


#
# Desugaring helpers
#


def desugar_if(
    loc: source.Loc,
    cond: ast.ExprNode,
    consequence: ast.ExprNode,
    alternative: ast.ExprNode,
) -> ast.VarExpr:
    return ast.VarExpr(
        loc=loc,
        pattern=ast.BindPattern(loc=cond.loc, name="$cond"),
        type=ast.PrimitiveType(loc=cond.loc, name="Bool"),
        init=cond,
        rest=ast.MatchExpr(
            loc=loc,
            value=ast.LidExpr(loc=cond.loc, name="$cond"),
            arms=(
                ast.MatchArm(
                    loc=consequence.loc,
                    pattern=ast.LiteralPattern(loc=cond.loc, value=True),
                    body=consequence,
                ),
                ast.MatchArm(
                    loc=alternative.loc,
                    pattern=ast.LiteralPattern(loc=cond.loc, value=False),
                    body=alternative,
                ),
            ),
        ),
    )


def require_bool(expr: ast.ExprNode) -> ast.VarExpr:
    return ast.VarExpr(
        loc=expr.loc,
        pattern=ast.BindPattern(loc=expr.loc, name="$bool"),
        type=ast.PrimitiveType(loc=expr.loc, name="Bool"),
        init=expr,
        rest=ast.LidExpr(loc=expr.loc, name="$bool"),
    )


def desugar_and(
    loc: source.Loc, left: ast.ExprNode, right: ast.ExprNode
) -> ast.VarExpr:
    return desugar_if(
        loc, left, require_bool(right), ast.LiteralExpr(loc=loc, value=False)
    )


def desugar_or(loc: source.Loc, left: ast.ExprNode, right: ast.ExprNode) -> ast.VarExpr:
    return desugar_if(
        loc, left, ast.LiteralExpr(loc=loc, value=True), require_bool(right)
    )


def desugar_fmt(
    loc: source.Loc,
    pieces: tuple[str, ...],
    arguments: tuple[ast.ExprNode, ...],
) -> ast.ExprNode:
    holes = len(pieces) - 1
    if len(arguments) != holes:
        raise UserError(
            loc,
            "argument-count",
            f"this format holds {holes} values, but {len(arguments)} follow",
        )
    parts: list[ast.ExprNode] = []
    for i, arg in enumerate(arguments):
        if pieces[i]:
            parts.append(ast.LiteralExpr(loc=loc, value=pieces[i]))
        parts.append(
            ast.StaticMethodCallExpr(
                loc=arg.loc,
                receiver=ast.IdType(loc=arg.loc, name="Display"),
                method="display",
                arguments=(arg,),
            )
        )
    if pieces[-1]:
        parts.append(ast.LiteralExpr(loc=loc, value=pieces[-1]))
    if not parts:
        return ast.LiteralExpr(loc=loc, value="")
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return ast.StaticMethodCallExpr(
            loc=loc,
            receiver=ast.IdType(loc=loc, name="Text"),
            method="concat",
            arguments=(parts[0], parts[1]),
        )
    span_expr = ast.MethodCallExpr(
        loc=loc,
        receiver=ast.ArrayExpr(loc=loc, elements=tuple(parts)),
        method="span",
    )
    return ast.StaticMethodCallExpr(
        loc=loc,
        receiver=ast.IdType(loc=loc, name="Text"),
        method="join",
        arguments=(span_expr,),
    )


def desugar_derive(data: ast.Data, trait_name: str, loc: source.Loc) -> ast.Impl:
    if trait_name not in ("PartialEq", "Eq"):
        raise UserError(loc, "not-derivable", f"{trait_name} cannot be derived")
    trait_type = ast.IdType(loc=loc, name=trait_name)
    formals = tuple(
        ast.Formal(
            loc=f.loc,
            name=f.name,
            bounds=(*f.bounds, ast.IdType(loc=loc, name=trait_name)),
        )
        for f in data.formals
    )
    target = ast.IdType(
        loc=loc,
        name=data.name,
        arguments=tuple(ast.IdType(loc=f.loc, name=f.name) for f in formals),
    )
    if trait_name == "Eq":
        return ast.Impl(loc=loc, formals=formals, type=target, trait=trait_type)

    def eq_expr(left: ast.ExprNode, right: ast.ExprNode) -> ast.ExprNode:
        return ast.StaticMethodCallExpr(
            loc=loc,
            receiver=ast.IdType(loc=loc, name="PartialEq"),
            method="eq",
            arguments=(left, right),
        )

    def eq_all(pairs: list[tuple[ast.ExprNode, ast.ExprNode]]) -> ast.ExprNode:
        if not pairs:
            return ast.LiteralExpr(loc=loc, value=True)
        expr = eq_expr(pairs[-1][0], pairs[-1][1])
        for left, right in reversed(pairs[:-1]):
            expr = desugar_if(
                loc, eq_expr(left, right), expr, ast.LiteralExpr(loc=loc, value=False)
            )
        return expr

    def bind_fields(case: ast.DataCase, prefix: str) -> tuple[ast.FieldPattern, ...]:
        return tuple(
            ast.FieldPattern(
                loc=loc,
                name=f.name,
                pattern=ast.BindPattern(loc=loc, name=f"{prefix}{i}"),
            )
            for i, f in enumerate(case.fields)
        )

    arms: list[ast.MatchArm] = []
    for case in data.cases:
        inner_body = eq_all(
            [
                (
                    ast.LidExpr(loc=loc, name=f"$l{i}"),
                    ast.LidExpr(loc=loc, name=f"$r{i}"),
                )
                for i in range(len(case.fields))
            ]
        )
        inner_arms: list[ast.MatchArm] = [
            ast.MatchArm(
                loc=loc,
                pattern=ast.NominalPattern(
                    loc=loc,
                    type=data.name,
                    case=case.name,
                    fields=bind_fields(case, "$r"),
                ),
                body=inner_body,
            )
        ]
        if len(data.cases) > 1:
            inner_arms.append(
                ast.MatchArm(
                    loc=loc,
                    pattern=ast.WildcardPattern(loc=loc),
                    body=ast.LiteralExpr(loc=loc, value=False),
                )
            )
        arms.append(
            ast.MatchArm(
                loc=loc,
                pattern=ast.NominalPattern(
                    loc=loc,
                    type=data.name,
                    case=case.name,
                    fields=bind_fields(case, "$l"),
                ),
                body=ast.MatchExpr(
                    loc=loc,
                    value=ast.LidExpr(loc=loc, name="other"),
                    arms=tuple(inner_arms),
                ),
            )
        )
    body = ast.MatchExpr(
        loc=loc, value=ast.LidExpr(loc=loc, name="self"), arms=tuple(arms)
    )

    eq_def = ast.Def(
        loc=loc,
        name="eq",
        self_kind="value",
        params=(
            ast.Param(loc=loc, name="other", type=ast.IdType(loc=loc, name="Self")),
        ),
        return_type=ast.PrimitiveType(loc=loc, name="Bool"),
        body=body,
    )
    return ast.Impl(
        loc=loc, formals=formals, type=target, trait=trait_type, defs=(eq_def,)
    )


def load_included_str(file: source.File, path_str: str, loc: source.Loc) -> str:
    rel = Path(path_str)
    if not path_str or rel.is_absolute():
        raise UserError(
            loc,
            "include-failed",
            f"include_str path must be relative to the source file: {path_str!r}",
        )
    target = file.path.parent / rel
    try:
        return target.read_bytes().decode("utf-8")
    except OSError as error:
        raise UserError(
            loc, "include-failed", f"cannot read {target}: {error.strerror or error}"
        ) from None
    except UnicodeDecodeError as error:
        raise UserError(
            loc, "include-failed", f"{target} is not valid UTF-8: {error.reason}"
        ) from None


#
# String escapes and formats
#


FORMAT = re.compile(r"(\{\{|\}\}|\{\})")
ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]{1,6}\}|.)")
ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "\\": "\\", '"': '"'}
PTR_KINDS: dict[str, vocab.PtrKind] = {"&": "strong", "^": "weak", "*": "raw"}
SELF_KINDS: dict[str, vocab.SelfKind] = {"&": "strong", "*": "raw"}
