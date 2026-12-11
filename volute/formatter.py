"""Format Volute source files directly from Tree-sitter concrete syntax trees.

There is no line width. Any comma-separated list written with a trailing comma
is laid out one item per line with trailing commas; any other list stays on one
line (except struct or enum-case fields that carry comments). Comments sit on
their own lines directly above the node they belong to.
"""

import math
import os
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import tree_sitter

from . import source
from .parser import (
    check_syntax,
    decode_format,
    decode_string,
    make_ts_parser,
    node_loc,
    node_text,
)

__all__ = ["format_files", "format_source"]


#
# Public API
#


def format_source(
    file: source.File, ts_parser: tree_sitter.Parser | None = None
) -> str:
    """Parse and format one Volute source file directly from its CST."""
    engine = make_ts_parser() if ts_parser is None else ts_parser
    root = engine.parse(file.text.encode("utf-8")).root_node
    check_syntax(root, file)
    return Formatter(file, place_comments(root)).format_file(root)


def format_files(
    paths: Sequence[Path],
    ts_parser: tree_sitter.Parser | None = None,
    *,
    check: bool = False,
) -> list[Path]:
    """Format Volute files (or directories recursively), returning paths that changed."""
    engine = make_ts_parser() if ts_parser is None else ts_parser
    changed: list[Path] = []
    for path in collect_volute_files(paths):
        original = path.read_bytes().decode("utf-8")
        formatted = format_source(source.File(path, original), engine)
        if formatted != original:
            changed.append(path)
            if not check:
                path.write_text(formatted, encoding="utf-8")
    return changed


#
# CST formatter
#


@dataclass(frozen=True)
class Formatter:
    file: source.File
    comments: Mapping[int, tuple[str, ...]]

    def format_file(self, root: tree_sitter.Node) -> str:
        export_node = root.child_by_field_name("export")
        import_node = root.child_by_field_name("import")
        sections = (
            "\n".join(comment_line(line) for line in self.node_comments(root)),
            self.format_export(export_node) if export_node is not None else "",
            self.format_imports(import_node) if import_node is not None else "",
            *(
                self.format_definition(defn)
                for defn in root.children_by_field_name("definition")
            ),
        )
        text = "\n\n".join(section for section in sections if section)
        return f"{text}\n" if text else ""

    def format_export(self, node: tree_sitter.Node) -> str:
        names = [node_text(n) for n in node.children_by_field_name("name")]
        return commented(
            self.node_comments(node), f"export {braces(names, has_trailing(node))}"
        )

    def format_imports(self, node: tree_sitter.Node) -> str:
        groups = node.children_by_field_name("group")
        if not groups:
            return ""
        body = "\n".join(self.format_import(g) for g in groups)
        return commented(self.node_comments(node), f"import {{\n{indent(body)}\n}}")

    def format_import(self, node: tree_sitter.Node) -> str:
        prefix = self.format_cfgs(node)
        module = self.field_text(node, "module")
        names = [node_text(n) for n in node.children_by_field_name("name")]
        return commented(
            self.node_comments(node),
            f"{prefix}{module} {braces(names, has_trailing(node))}",
        )

    def format_definition(self, node: tree_sitter.Node) -> str:
        match node.type:
            case "struct":
                text = self.format_struct(node)
            case "enum":
                text = self.format_enum(node)
            case "trait":
                text = self.format_trait(node)
            case _:
                text = self.format_impl(node)
        return commented(self.node_comments(node), text)

    def format_struct(self, node: tree_sitter.Node) -> str:
        prefix = self.format_cfgs(node) + self.format_derives(node)
        name = self.field_text(node, "name")
        if node.child_by_field_name("extern") is not None:
            head = f"struct extern {name}"
        else:
            formals = self.format_formals(node.child_by_field_name("formals"))
            head = f"struct {name}{formals}"
            fields = node.children_by_field_name("field")
            if fields:
                head += f" {self.format_fields(fields, has_trailing(node))}"
        text = prefix + head
        defs = node.children_by_field_name("def_list")
        if defs:
            text += f"\n{indent(self.format_defs(defs))}"
        return text

    def format_enum(self, node: tree_sitter.Node) -> str:
        prefix = self.format_cfgs(node) + self.format_derives(node)
        name = self.field_text(node, "name")
        formals = self.format_formals(node.child_by_field_name("formals"))
        cases = "\n".join(
            self.format_enum_case(c) for c in node.children_by_field_name("case")
        )
        text = f"{prefix}enum {name}{formals}\n{indent(cases)}"
        defs = node.children_by_field_name("def_list")
        if defs:
            text += f"\n\n{indent(self.format_defs(defs))}"
        return text

    def format_enum_case(self, node: tree_sitter.Node) -> str:
        body = self.field_text(node, "name")
        fields = node.children_by_field_name("field")
        if fields:
            body += f" {self.format_fields(fields, has_trailing(node))}"
        return commented(self.node_comments(node), prefix_bar(body))

    def format_fields(self, fields: Sequence[tree_sitter.Node], trailing: bool) -> str:
        items = [self.format_field(f) for f in fields]
        if trailing:
            return listed("{", items, "}", True)
        if any(self.node_comments(f) for f in fields):
            return f"{{\n{indent(',\n'.join(items))}\n}}"
        return braces(items, False)

    def format_field(self, node: tree_sitter.Node) -> str:
        return commented(
            self.node_comments(node),
            self.format_param(self.required(node, "declaration")),
        )

    def format_cfgs(self, node: tree_sitter.Node) -> str:
        cfg_list = node.child_by_field_name("cfg")
        if cfg_list is None:
            return ""
        lines: list[str] = []
        for attr in cfg_list.named_children:
            if attr.type != "cfg_attribute":
                continue
            preds = [
                f"{self.field_text(p, 'key')} = {self.field_text(p, 'value')}"
                for p in attr.children_by_field_name("predicate")
            ]
            lines.append(f"cfg{listed('(', preds, ')', has_trailing(attr))}\n")
        return "".join(lines)

    def format_derives(self, node: tree_sitter.Node) -> str:
        attrs = node.children_by_field_name("derive")
        traits = [
            node_text(t) for a in attrs for t in a.children_by_field_name("trait")
        ]
        if not traits:
            return ""
        trailing = any(has_trailing(a) for a in attrs)
        return f"derive{listed('(', traits, ')', trailing)}\n"

    def format_trait(self, node: tree_sitter.Node) -> str:
        prefix = self.format_cfgs(node)
        formals = self.format_formals(node.child_by_field_name("formals"))
        supers = " + ".join(
            self.format_type(s) for s in node.children_by_field_name("super")
        )
        head = f"{prefix}trait {self.field_text(node, 'name')}{formals}" + (
            f": {supers}" if supers else ""
        )
        body = node.children_by_field_name("body")
        if body:
            return f"{head} =\n{indent(self.format_defs(body))}"
        return head

    def format_impl(self, node: tree_sitter.Node) -> str:
        prefix = self.format_cfgs(node)
        formals_node = node.child_by_field_name("formals")
        head = f"for{self.format_formals(formals_node)}\n" if formals_node else ""
        trait_node = node.child_by_field_name("trait")
        trait = f": {self.format_type(trait_node)}" if trait_node is not None else ""
        defs = node.children_by_field_name("def_list")
        body = f" =\n{indent(self.format_defs(defs))}" if defs else ""
        return (
            f"{prefix}{head}impl {self.format_type(self.required(node, 'type'))}"
            f"{trait}{body}"
        )

    def format_defs(self, defs: Sequence[tree_sitter.Node]) -> str:
        return "\n\n".join(self.format_def(d) for d in defs)

    def format_def(self, node: tree_sitter.Node) -> str:
        text = self.format_signature(node)
        kind = node.type
        if kind in ("extern_def", "intrinsic_def"):
            kw = "intrinsic" if kind == "intrinsic_def" else "extern"
            link = decode_string(
                self.field_text(node, "link_name"), node_loc(self.file, node)
            )
            text = f"{kw} {text} from {string_literal(link)}"
        elif (body_node := node.child_by_field_name("body")) is not None:
            body = self.format_expr(body_node)
            text += f" =\n{indent(body)}" if "\n" in body else f" = {body}"
        return commented(self.node_comments(node), text)

    def format_signature(self, node: tree_sitter.Node) -> str:
        params_node = self.required(node, "params")
        params: list[str] = []
        if params_node.child_by_field_name("self") is not None:
            sk = params_node.child_by_field_name("self_kind")
            params.append("self" if sk is None else f"{node_text(sk)}self")
        params.extend(
            self.format_param(c) for c in params_node.named_children if not c.is_extra
        )
        noa = " noa" if node.child_by_field_name("noa") is not None else ""
        ret = node.child_by_field_name("return_type")
        returns = f" -> {self.format_type(ret)}" if ret is not None else ""
        formals = self.format_formals(node.child_by_field_name("formals"))
        return (
            f"def {self.field_text(node, 'name')}{formals}"
            + listed("(", params, ")", has_trailing(params_node))
            + noa
            + returns
        )

    def format_formals(self, node: tree_sitter.Node | None) -> str:
        if node is None:
            return ""
        items = [self.format_formal(f) for f in node.children_by_field_name("formal")]
        return listed("<", items, ">", has_trailing(node))

    def format_formal(self, node: tree_sitter.Node) -> str:
        name = self.field_text(node, "name")
        value_type = node.child_by_field_name("value_type")
        if value_type is not None:
            return f"{name}: {self.format_type(value_type)}"
        bounds = " + ".join(
            self.format_type(b) for b in node.children_by_field_name("bound")
        )
        default_node = node.child_by_field_name("default")
        result = f"{name}: {bounds}" if bounds else name
        if default_node is not None:
            result += f" = {self.format_type(default_node)}"
        return result

    def format_param(self, node: tree_sitter.Node) -> str:
        return (
            f"{self.field_text(node, 'name')}: "
            f"{self.format_type(self.required(node, 'type'))}"
        )

    #
    # Expressions
    #

    def format_expr(self, node: tree_sitter.Node) -> str:
        match node.type:
            case "bool_expr":
                text = self.field_text(node, "value")
            case "int_expr":
                text = str(int(self.field_text(node, "value")))
            case "float_expr":
                raw = self.field_text(node, "value")
                val = float(raw)
                text = repr(val) if math.isfinite(val) else raw
            case "string_expr":
                raw = self.field_text(node, "value")
                text = string_literal(decode_string(raw, node_loc(self.file, node)))
            case "lid_expr":
                text = self.field_text(node, "name")
            case "paren_expr":
                text = self.format_paren(node)
            case "var_expr":
                text = self.format_var(node)
            case "sequence_expr":
                first = self.format_expr(self.required(node, "first"))
                rest = self.format_expr(self.required(node, "rest"))
                text = f"{first};\n{rest}"
            case "assign_expr":
                target = self.format_expr(self.required(node, "target"))
                val_node = self.required(node, "value")
                text = (
                    f"{target} <-{self.hang_rhs(val_node, self.format_expr(val_node))}"
                )
            case "while_expr":
                cond = self.format_expr(self.required(node, "condition"))
                body_node = self.required(node, "body")
                body = self.format_expr(body_node)
                text = f"while {cond} do{self.hang_loop(body_node, body)}"
            case "loop_expr":
                body_node = self.required(node, "body")
                text = f"loop{self.hang_loop(body_node, self.format_expr(body_node))}"
            case "break_expr":
                text = "break"
            case "continue_expr":
                text = "continue"
            case "if_expr":
                text = self.format_if(node)
            case "match_expr":
                arms = "\n".join(
                    self.format_match_arm(a) for a in node.children_by_field_name("arm")
                )
                text = f"match {self.format_expr(self.required(node, 'value'))} with\n{indent(arms)}"
            case "array_expr":
                items = [
                    self.format_expr(e) for e in node.children_by_field_name("element")
                ]
                text = listed("[", items, "]", has_trailing(node))
            case "construction_expr":
                fields = [
                    self.format_record_field(f)
                    for f in node.children_by_field_name("field")
                ]
                ty = self.format_type(self.required(node, "type"))
                text = f"{ty} {braces(fields, has_trailing(node))}"
            case "case_expr":
                fields = [
                    self.format_record_field(f)
                    for f in node.children_by_field_name("field")
                ]
                suffix = f" {braces(fields, has_trailing(node))}" if fields else ""
                ty = self.format_type(self.required(node, "type"))
                text = f"{ty}::{self.field_text(node, 'case')}{suffix}"
            case "conversion_expr":
                ty = self.field_text(node, "type")
                text = f"{ty}({self.format_expr(self.required(node, 'value'))})"
            case "fmt_expr":
                fmt_node = self.required(node, "format")
                pieces = decode_format(
                    node_text(fmt_node), node_loc(self.file, fmt_node)
                )
                items = [
                    format_literal(pieces),
                    *(
                        self.format_expr(a)
                        for a in node.children_by_field_name("argument")
                    ),
                ]
                text = "fmt" + listed("(", items, ")", has_trailing(node))
            case "include_str_expr":
                path_str = decode_string(
                    self.field_text(node, "path"), node_loc(self.file, node)
                )
                text = "include_str" + listed(
                    "(", [string_literal(path_str)], ")", has_trailing(node)
                )
            case "index_expr":
                recv = self.format_expr(self.required(node, "receiver"))
                idx = self.format_expr(self.required(node, "index"))
                text = f"{recv}[{idx}]"
            case "method_call_expr":
                types = self.format_type_args(
                    node.child_by_field_name("type_arguments")
                )
                args = self.format_args(self.required(node, "arguments"))
                recv = self.format_expr(self.required(node, "receiver"))
                head = f"{recv}.{self.field_text(node, 'method')}"
                text = f"{head}{f'::{types}' if types else ''}{args}"
            case "static_method_call_expr":
                types = self.format_type_args(
                    node.child_by_field_name("type_arguments")
                )
                args = self.format_args(self.required(node, "arguments"))
                recv = self.format_type(self.required(node, "receiver"))
                text = f"{recv}::{self.field_text(node, 'method')}{types}{args}"
            case "dot_expr":
                recv = self.format_expr(self.required(node, "receiver"))
                text = f"{recv}.{self.field_text(node, 'member')}"
            case "unary_expr":
                op = self.field_text(node, "operator")
                text = f"{op}{self.format_expr(self.required(node, 'operand'))}"
            case _:
                left = self.format_expr(self.required(node, "left"))
                op = self.field_text(node, "operator")
                right = self.format_expr(self.required(node, "right"))
                text = f"{left} {op} {right}"
        return commented(self.node_comments(node), text)

    def format_paren(self, node: tree_sitter.Node) -> str:
        inner_node = node.child_by_field_name("value")
        if inner_node is None:
            return "()"
        inner = self.format_expr(inner_node)
        if inner_node.type in ("var_expr", "sequence_expr") or "\n" in inner:
            return f"( {indent_rest(inner)} )"
        return f"({inner})"

    def format_var(self, node: tree_sitter.Node) -> str:
        ty_node = node.child_by_field_name("type")
        annotation = f": {self.format_type(ty_node)}" if ty_node is not None else ""
        init_node = self.required(node, "init")
        init = self.format_expr(init_node)
        pat = self.format_pattern(self.required(node, "pattern"))
        head = f"var {pat}{annotation} ={self.hang_rhs(init_node, init)};"
        return f"{head}\n{self.format_expr(self.required(node, 'rest'))}"

    def format_if(self, node: tree_sitter.Node, *, multiline: bool = False) -> str:
        cond = self.format_expr(self.required(node, "condition"))
        cons_node = self.required(node, "consequence")
        alt_node = self.required(node, "alternative")
        cons = self.format_expr(cons_node)
        if (
            not multiline
            and "\n" not in cond
            and "\n" not in cons
            and alt_node.type != "if_expr"
        ):
            alt = self.format_expr(alt_node)
            if "\n" not in alt:
                return f"if {cond} then {cons} else {alt}"
        then_part = self.hang_branch(cons_node, cons)
        else_part = self.format_else(alt_node)
        return f"if {cond} then{then_part}\nelse{else_part}"

    def format_match_arm(self, node: tree_sitter.Node) -> str:
        pat = prefix_bar(self.format_pattern(self.required(node, "pattern")))
        body = self.format_expr(self.required(node, "body"))
        text = f"{pat} ->\n{indent(body)}" if "\n" in body else f"{pat} -> {body}"
        return commented(self.node_comments(node), text)

    def format_record_field(self, node: tree_sitter.Node) -> str:
        text = (
            f"{self.field_text(node, 'name')} = "
            f"{self.format_expr(self.required(node, 'value'))}"
        )
        return commented(self.node_comments(node), text)

    def format_args(self, node: tree_sitter.Node) -> str:
        items = [self.format_expr(c) for c in node.named_children if not c.is_extra]
        return listed("(", items, ")", has_trailing(node))

    def is_paren_block(self, node: tree_sitter.Node, text: str) -> bool:
        return (
            node.type == "paren_expr" and not self.node_comments(node) and "\n" in text
        )

    def hang_branch(self, node: tree_sitter.Node, text: str) -> str:
        if self.is_paren_block(node, text):
            return f"\n{text}"
        return f"\n{indent(text)}"

    def format_else(self, node: tree_sitter.Node) -> str:
        if node.type == "if_expr" and not self.node_comments(node):
            return f" {self.format_if(node, multiline=True)}"
        return self.hang_branch(node, self.format_expr(node))

    def hang_loop(self, node: tree_sitter.Node, text: str) -> str:
        if self.is_paren_block(node, text):
            return f"\n{text}"
        if "\n" in text:
            return f"\n{indent(text)}"
        return f" {text}"

    def hang_rhs(self, node: tree_sitter.Node, text: str) -> str:
        if self.is_paren_block(node, text):
            return f"\n{text}"
        if self.node_comments(node) or (
            "\n" in text and node.type in ("if_expr", "while_expr", "loop_expr")
        ):
            return f"\n{indent(text)}"
        return f" {text}"

    #
    # Patterns and types
    #

    def format_pattern(self, node: tree_sitter.Node) -> str:
        if node.type == "pattern":
            return self.format_pattern(node.named_children[0])
        match node.type:
            case "hole":
                return "_"
            case "lid":
                return node_text(node)
            case "literal_pattern":
                val = node.child_by_field_name("value")
                if val is None:
                    return "()"
                sign = "-" if node.child_by_field_name("negative") is not None else ""
                raw = node_text(val)
                match val.type:
                    case "int_literal":
                        return f"{sign}{int(raw)}"
                    case "float_literal":
                        fval = float(raw)
                        return f"{sign}{repr(fval) if math.isfinite(fval) else raw}"
                    case "string_literal":
                        return string_literal(
                            decode_string(raw, node_loc(self.file, node))
                        )
                    case _:
                        return raw
            case "case_pattern":
                fields = [
                    self.format_field_pattern(f)
                    for f in node.children_by_field_name("field")
                ]
                suffix = f" {braces(fields, has_trailing(node))}" if fields else ""
                return (
                    f"{self.field_text(node, 'type')}::"
                    f"{self.field_text(node, 'case')}{suffix}"
                )
            case _:
                fields = braces(
                    [
                        self.format_field_pattern(f)
                        for f in node.children_by_field_name("field")
                    ],
                    has_trailing(node),
                )
                return f"{self.field_text(node, 'type')} {fields}"

    def format_field_pattern(self, node: tree_sitter.Node) -> str:
        name = self.field_text(node, "name")
        pat = node.child_by_field_name("pattern")
        if pat is None:
            return name
        return f"{name} = {self.format_pattern(pat)}"

    def format_type(self, node: tree_sitter.Node) -> str:
        match node.type:
            case "tid":
                return node_text(node)
            case "id_type":
                args = self.format_type_args(node.child_by_field_name("arguments"))
                return f"{self.field_text(node, 'name')}{args}"
            case "primitive_type":
                return node_text(node)
            case "array_type":
                length_node = node.child_by_field_name("length")
                length = "" if length_node is None else self.format_expr(length_node)
                return f"[{length}]{self.format_type(self.required(node, 'element'))}"
            case _:
                return (
                    f"{self.field_text(node, 'kind')}"
                    f"{self.format_type(self.required(node, 'target'))}"
                )

    def format_type_args(self, node: tree_sitter.Node | None) -> str:
        if node is None:
            return ""
        items: list[str] = []
        for idx, child in enumerate(node.children):
            if not child.is_named or child.is_extra:
                continue
            if node.field_name_for_child(idx) == "value":
                items.append(self.format_expr(child))
            else:
                items.append(self.format_type(child))
        return listed("<", items, ">", has_trailing(node))

    def node_comments(self, node: tree_sitter.Node) -> tuple[str, ...]:
        return self.comments.get(node.id, ())

    def required(self, node: tree_sitter.Node, name: str) -> tree_sitter.Node:
        found = node.child_by_field_name(name)
        assert found is not None, f"missing field {name!r} on {node.type!r}"
        return found

    def field_text(self, node: tree_sitter.Node, name: str) -> str:
        return node_text(self.required(node, name))


#
# Comment placement
#


def place_comments(root: tree_sitter.Node) -> dict[int, tuple[str, ...]]:
    """Map each CST node id to the comment lines attached above it."""
    starts = line_starts(root)
    found = tuple(leaves(root))
    tokens = tuple(leaf for leaf in found if leaf.type != "comment")
    comment_nodes = tuple(leaf for leaf in found if leaf.type == "comment")
    token_rows = {token.start_point.row for token in tokens}
    placed: dict[int, tuple[str, ...]] = {}
    for start_row, end_row, start_byte, lines in comment_blocks(
        comment_nodes, token_rows
    ):
        owner = comment_owner(start_row, end_row, start_byte, tokens, starts) or root
        placed[owner.id] = placed.get(owner.id, ()) + lines
    return placed


def comment_blocks(
    comments: tuple[tree_sitter.Node, ...], token_rows: set[int]
) -> Iterator[tuple[int, int, int, tuple[str, ...]]]:
    """Group consecutive full-line `#` comments into blocks; trailing comments stand alone."""
    index = 0
    while index < len(comments):
        first = comments[index]
        start_row = first.start_point.row
        end_row = first.end_point.row
        lines = [comment_line_text(first)]
        index += 1
        if start_row not in token_rows:
            while index < len(comments):
                nxt = comments[index]
                if (
                    nxt.start_point.row != end_row + 1
                    or nxt.start_point.row in token_rows
                ):
                    break
                lines.append(comment_line_text(nxt))
                end_row = nxt.end_point.row
                index += 1
        yield start_row, end_row, first.start_byte, tuple(lines)


def comment_owner(
    start_row: int,
    end_row: int,
    start_byte: int,
    tokens: tuple[tree_sitter.Node, ...],
    starts: dict[int, tree_sitter.Node],
) -> tree_sitter.Node | None:
    """The line start a comment block belongs to, or None for the file."""
    first = bisect_left(tokens, start_row, key=lambda token: token.start_point.row)
    if first == len(tokens):
        return None
    if first == 0 and tokens[0].start_point.row > end_row + 1:
        return None
    if tokens[first].start_point.row == start_row:
        after_parens = skip_leading_block_parens(tokens, first, start_row, start_byte)
        if after_parens is not None:
            first = after_parens
            if first == len(tokens):
                return None
    return line_start_around(tokens[first], starts)


def skip_leading_block_parens(
    tokens: tuple[tree_sitter.Node, ...],
    first: int,
    row: int,
    comment_byte: int,
) -> int | None:
    """When a comment line has only opening `(` tokens before `#`, advance past them."""
    index = first
    saw_paren = False
    while (
        index < len(tokens)
        and tokens[index].start_point.row == row
        and tokens[index].start_byte < comment_byte
    ):
        token = tokens[index]
        parent = token.parent
        if (
            token.type != "("
            or parent is None
            or parent.type != "paren_expr"
            or parent.child_by_field_name("value") is None
        ):
            return None
        saw_paren = True
        index += 1
    return index if saw_paren else None


def line_start_around(
    token: tree_sitter.Node, starts: dict[int, tree_sitter.Node]
) -> tree_sitter.Node | None:
    """The innermost line start containing `token`, including a leading `|` or `else`."""
    leads = [
        lead
        for lead, node in starts.items()
        if lead <= token.start_byte < node.end_byte
    ]
    return starts[max(leads)] if leads else None


def line_starts(root: tree_sitter.Node) -> dict[int, tree_sitter.Node]:
    """Nodes a formatter may start a line with, keyed by first-token byte offset."""
    starts: dict[int, tree_sitter.Node] = {}
    add_line_starts(root, starts)
    return starts


def add_line_starts(
    node: tree_sitter.Node, starts: dict[int, tree_sitter.Node]
) -> None:
    before: tree_sitter.Node | None = None
    for index, child in enumerate(node.children):
        if starts_a_line(node, child, node.field_name_for_child(index)):
            starts.setdefault(child.start_byte, child)
            if before is not None and before.type in ("|", "else"):
                starts.setdefault(before.start_byte, child)
        before = before if child.is_extra else child
        add_line_starts(child, starts)


def starts_a_line(
    node: tree_sitter.Node, child: tree_sitter.Node, field_name: str | None
) -> bool:
    if child.is_extra:
        return False
    match (node.type, field_name):
        case ("file", "import"):
            return child.child_by_field_name("group") is not None
        case (
            ("file", "export" | "definition")
            | ("import", "group")
            | ("struct", "field" | "def_list")
            | ("enum", "case" | "def_list")
            | ("enum_case", "field")
            | ("trait", "body")
            | ("impl", "def_list")
            | ("def", "body")
            | ("match_expr", "arm")
            | ("match_arm", "body")
            | ("paren_expr", "value")
            | ("var_expr", "init" | "rest")
            | ("sequence_expr", "rest")
            | ("if_expr", "consequence" | "alternative")
            | ("while_expr" | "loop_expr", "body")
            | ("assign_expr", "value")
        ):
            return True
        case (
            ("array_expr", "element")
            | ("construction_expr" | "case_expr", "field")
            | ("fmt_expr" | "argument_list", "argument")
        ):
            return has_trailing(node)
        case _:
            return False


def leaves(node: tree_sitter.Node) -> Iterator[tree_sitter.Node]:
    if not node.children:
        yield node
    for child in node.children:
        yield from leaves(child)


def comment_line_text(comment: tree_sitter.Node) -> str:
    return node_text(comment).removeprefix("#").removeprefix(" ")


#
# List and literal helpers
#


def has_trailing(node: tree_sitter.Node | None) -> bool:
    return node is not None and node.child_by_field_name("trailing_comma") is not None


def listed(
    opening: str, items: Sequence[str], closing: str, trailing_comma: bool
) -> str:
    """Format items between delimiters; trailing comma forces one item per line."""
    if trailing_comma:
        body = indent("".join(f"{item},\n" for item in items))
        return f"{opening}\n{body}{closing}"
    return opening + ", ".join(items) + closing


def braces(items: Sequence[str], trailing_comma: bool) -> str:
    """Format brace-delimited items, with inner spaces when non-empty on one line."""
    if items and not trailing_comma:
        return f"{{ {', '.join(items)} }}"
    return listed("{", items, "}", trailing_comma)


def prefix_bar(text: str) -> str:
    return f"| {indent_rest(text)}"


def indent(text: str) -> str:
    return "\n".join(f"  {line}" if line else line for line in text.split("\n"))


def indent_rest(text: str) -> str:
    first, sep, rest = text.partition("\n")
    return f"{first}\n{indent(rest)}" if sep else first


def commented(comments: tuple[str, ...], text: str) -> str:
    if not comments:
        return text
    return "\n".join((*(comment_line(line) for line in comments), text))


def comment_line(line: str) -> str:
    return f"# {line}" if line else "#"


def string_literal(text: str) -> str:
    return '"' + "".join(escape_char(c) for c in text) + '"'


def escape_char(char: str) -> str:
    if char in ESCAPES:
        return ESCAPES[char]
    if ord(char) < 0x20:
        return f"\\u{{{ord(char):x}}}"
    return char


def format_literal(pieces: tuple[str, ...]) -> str:
    doubled = (piece.replace("{", "{{").replace("}", "}}") for piece in pieces)
    return string_literal("{}".join(doubled))


ESCAPES: dict[str, str] = {
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\0": "\\0",
    "\\": "\\\\",
    '"': '\\"',
}


#
# File discovery
#


def collect_volute_files(paths: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for root in paths:
        candidates = walk_volute_files(root) if root.is_dir() else [root]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)
    return found


def walk_volute_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
        )
        base = Path(current)
        for name in sorted(files):
            if name.endswith(".volute"):
                found.append(base / name)
    return found


SKIP_DIRS = frozenset({"build", "dist", "node_modules", "__pycache__"})
