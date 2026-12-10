"""Format Volute source files directly from their syntax trees.

There is no line width. Any comma-separated list written with a trailing comma
is laid out one item per line with trailing commas; any other list stays on one
line (except struct or enum-case fields that carry comments). Comments sit on
their own lines directly above the node they belong to.
"""

import math
from collections.abc import Sequence

from . import ast, vocab

__all__ = ["format_file"]


#
# Public API
#


def format_file(file: ast.File) -> str:
    """Format a parsed Volute file: file comments, exports, imports, definitions."""
    sections = (
        "\n".join(comment_line(line) for line in file.comments),
        *(format_export(export) for export in file.exports),
        format_imports(file.import_comments, file.imports),
        *(format_definition(defn) for defn in file.definitions),
    )
    text = "\n\n".join(section for section in sections if section)
    return f"{text}\n" if text else ""


#
# Modules and definitions
#


def format_export(node: ast.Export) -> str:
    text = f"export {braces(node.names, node.trailing_comma)}"
    return commented(node.comments, text)


def format_imports(comments: tuple[str, ...], imports: tuple[ast.Import, ...]) -> str:
    if not imports:
        return ""
    groups = "\n".join(format_import(group) for group in imports)
    return commented(comments, f"import {{\n{indent(groups)}\n}}")


def format_import(node: ast.Import) -> str:
    text = f"{node.module} {braces(node.names, node.trailing_comma)}"
    return commented(node.comments, text)


def format_definition(node: ast.Definition) -> str:
    match node:
        case ast.Struct():
            text = format_struct(node)
        case ast.Enum():
            text = format_enum(node)
        case ast.Trait():
            text = format_trait(node)
        case ast.Impl():
            text = format_impl(node)
    return commented(node.comments, text)


def format_struct(node: ast.Struct) -> str:
    prefix = format_derives(node.derives, node.derives_trailing_comma)
    if node.is_extern:
        head = f"struct extern {node.name}"
    else:
        head = (
            f"struct {node.name}"
            f"{format_formals(node.formals, node.formals_trailing_comma)}"
        )
        if node.field_list:
            head += f" {format_fields(node.field_list, node.field_list_trailing_comma)}"
    text = prefix + head
    if node.def_list:
        text += f"\n{indent(format_defs(node.def_list))}"
    return text


def format_enum(node: ast.Enum) -> str:
    prefix = format_derives(node.derives, node.derives_trailing_comma)
    head = (
        f"enum {node.name}{format_formals(node.formals, node.formals_trailing_comma)}"
    )
    cases = "\n".join(format_enum_case(case) for case in node.cases)
    text = f"{prefix}{head}\n{indent(cases)}"
    if node.def_list:
        text += f"\n\n{indent(format_defs(node.def_list))}"
    return text


def format_enum_case(node: ast.EnumCase) -> str:
    body = node.name
    if node.fields:
        body += f" {format_fields(node.fields, node.trailing_comma)}"
    return commented(node.comments, prefix_bar(body))


def format_fields(fields: tuple[ast.Field, ...], trailing_comma: bool) -> str:
    items = [format_field(field) for field in fields]
    if trailing_comma:
        return listed("{", items, "}", True)
    if any(field.comments for field in fields):
        return f"{{\n{indent(',\n'.join(items))}\n}}"
    return braces(items, False)


def format_field(node: ast.Field) -> str:
    return commented(node.comments, format_param(node.declaration))


def format_derives(traits: tuple[ast.IdType, ...], trailing_comma: bool) -> str:
    if not traits:
        return ""
    args = listed("(", [format_type(trait) for trait in traits], ")", trailing_comma)
    return f"derive{args}\n"


def format_trait(node: ast.Trait) -> str:
    supers = " + ".join(format_type(s) for s in node.supers)
    head = f"trait {node.name}" + (f": {supers}" if supers else "")
    if node.body:
        return f"{head} =\n{indent(format_defs(node.body))}"
    return head


def format_impl(node: ast.Impl) -> str:
    head = (
        f"for{format_formals(node.formals, node.formals_trailing_comma)}\n"
        if node.formals
        else ""
    )
    trait = f": {format_type(node.trait)}" if node.trait is not None else ""
    body = f" =\n{indent(format_defs(node.def_list))}" if node.def_list else ""
    return f"{head}impl {format_type(node.type)}{trait}{body}"


def format_defs(defs: tuple[ast.Def, ...]) -> str:
    return "\n\n".join(format_def(defn) for defn in defs)


def format_def(node: ast.Def) -> str:
    text = format_signature(node)
    if node.link_name is not None:
        keyword = "intrinsic" if node.is_intrinsic else "extern"
        text = f"{keyword} {text} from {string_literal(node.link_name)}"
    elif node.body is not None:
        body = format_expr(node.body)
        text += f" =\n{indent(body)}" if "\n" in body else f" = {body}"
    return commented(node.comments, text)


def format_signature(node: ast.Def) -> str:
    params: list[str] = []
    if node.self_kind is not None:
        params.append(SELF_PARAMS[node.self_kind])
    params.extend(format_param(p) for p in node.params)
    noa = " noa" if node.noa else ""
    returns = (
        f" -> {format_type(node.return_type)}" if node.return_type is not None else ""
    )
    return (
        f"def {node.name}{format_formals(node.formals, node.formals_trailing_comma)}"
        + listed("(", params, ")", node.params_trailing_comma)
        + noa
        + returns
    )


def format_formals(nodes: tuple[ast.Formal, ...], trailing_comma: bool) -> str:
    if not nodes:
        return ""
    return listed("<", [format_formal(f) for f in nodes], ">", trailing_comma)


def format_formal(node: ast.Formal) -> str:
    bounds = " + ".join(format_type(b) for b in node.bounds)
    return f"{node.name}: {bounds}" if bounds else node.name


def format_param(node: ast.Param) -> str:
    return f"{node.name}: {format_type(node.type)}"


#
# Expressions
#


def format_expr(node: ast.ExprNode) -> str:
    match node:
        case ast.BoolExpr():
            text = "true" if node.value else "false"
        case ast.IntExpr():
            text = str(node.value)
        case ast.FloatExpr():
            text = float_literal(node)
        case ast.StringExpr():
            text = string_literal(node.value)
        case ast.LidExpr():
            text = node.name
        case ast.ParenExpr():
            text = format_paren(node)
        case ast.VarExpr():
            text = format_var(node)
        case ast.SequenceExpr():
            text = f"{format_expr(node.first)};\n{format_expr(node.rest)}"
        case ast.AssignExpr():
            text = format_assign(node)
        case ast.LoopExpr():
            text = format_loop(node)
        case ast.BreakExpr():
            text = "break"
        case ast.ContinueExpr():
            text = "continue"
        case ast.IfExpr():
            text = format_if(node)
        case ast.MatchExpr():
            text = format_match(node)
        case ast.ArrayExpr():
            items = [format_expr(e) for e in node.elements]
            text = listed("[", items, "]", node.trailing_comma)
        case ast.RecordExpr():
            fields = [format_record_field(f) for f in node.fields]
            text = braces(fields, node.trailing_comma)
        case ast.ConstructionExpr():
            fields = [format_record_field(f) for f in node.fields]
            text = f"{format_type(node.type)} {braces(fields, node.trailing_comma)}"
        case ast.CaseExpr():
            fields = [format_record_field(f) for f in node.fields]
            suffix = f" {braces(fields, node.trailing_comma)}" if fields else ""
            text = f"{format_type(node.type)}::{node.case}{suffix}"
        case ast.ConversionExpr():
            text = f"{node.type.name}({format_expr(node.value)})"
        case ast.FmtExpr():
            items = [
                format_literal(node.pieces),
                *(format_expr(a) for a in node.arguments),
            ]
            text = "fmt" + listed("(", items, ")", node.trailing_comma)
        case ast.IncludeStrExpr():
            text = "include_str" + listed(
                "(", [string_literal(node.path)], ")", node.trailing_comma
            )
        case ast.IndexExpr():
            text = f"{format_expr(node.receiver)}[{format_expr(node.index)}]"
        case ast.MethodCallExpr():
            types = format_type_arguments(
                node.type_arguments, node.type_arguments_trailing_comma
            )
            args = format_arguments(node.arguments, node.arguments_trailing_comma)
            head = f"{format_expr(node.receiver)}.{node.method}"
            text = f"{head}{f'::{types}' if types else ''}{args}"
        case ast.StaticMethodCallExpr():
            types = format_type_arguments(
                node.type_arguments, node.type_arguments_trailing_comma
            )
            args = format_arguments(node.arguments, node.arguments_trailing_comma)
            text = f"{format_type(node.receiver)}::{node.method}{types}{args}"
        case ast.DotExpr():
            text = f"{format_expr(node.receiver)}.{node.member}"
        case ast.UnaryExpr():
            text = f"{node.operator}{format_expr(node.operand)}"
        case ast.BinaryExpr():
            text = f"{format_expr(node.left)} {node.operator} {format_expr(node.right)}"
    return commented(node.comments, text)


def format_paren(node: ast.ParenExpr) -> str:
    if node.value is None:
        return "()"
    inner = format_expr(node.value)
    if isinstance(node.value, (ast.VarExpr, ast.SequenceExpr)) or "\n" in inner:
        return f"( {indent_rest(inner)} )"
    return f"({inner})"


def format_var(node: ast.VarExpr) -> str:
    annotation = f": {format_type(node.type)}" if node.type is not None else ""
    init = format_expr(node.init)
    head = (
        f"var {format_pattern(node.pattern)}{annotation} ={hang_rhs(node.init, init)};"
    )
    return f"{head}\n{format_expr(node.rest)}"


def format_assign(node: ast.AssignExpr) -> str:
    target = format_expr(node.target)
    value = format_expr(node.value)
    return f"{target} <-{hang_rhs(node.value, value)}"


def format_loop(node: ast.LoopExpr) -> str:
    if isinstance(node.body, ast.IfExpr):
        cond = format_expr(node.body.condition)
        step = format_expr(node.body.consequence)
        return f"while {cond} do{hang_loop(node.body.consequence, step)}"
    step = format_expr(node.body)
    return f"loop{hang_loop(node.body, step)}"


def format_if(node: ast.IfExpr, *, multiline: bool = False) -> str:
    cond = format_expr(node.condition)
    cons = format_expr(node.consequence)
    if (
        not multiline
        and "\n" not in cond
        and "\n" not in cons
        and not isinstance(node.alternative, ast.IfExpr)
    ):
        alt = format_expr(node.alternative)
        if "\n" not in alt:
            return f"if {cond} then {cons} else {alt}"
    then_part = hang_branch(node.consequence, cons)
    else_part = format_else(node.alternative)
    return f"if {cond} then{then_part}\nelse{else_part}"


def format_match(node: ast.MatchExpr) -> str:
    arms = "\n".join(format_match_arm(arm) for arm in node.arms)
    return f"match {format_expr(node.value)} with\n{indent(arms)}"


def format_match_arm(node: ast.MatchArm) -> str:
    pat = prefix_bar(format_pattern(node.pattern))
    body = format_expr(node.body)
    text = f"{pat} ->\n{indent(body)}" if "\n" in body else f"{pat} -> {body}"
    return commented(node.comments, text)


def format_record_field(node: ast.RecordField) -> str:
    text = f"{node.name} = {format_expr(node.value)}"
    return commented(node.comments, text)


def format_arguments(nodes: tuple[ast.ExprNode, ...], trailing_comma: bool) -> str:
    return listed("(", [format_expr(n) for n in nodes], ")", trailing_comma)


def is_paren_block(node: ast.ExprNode, text: str) -> bool:
    return isinstance(node, ast.ParenExpr) and not node.comments and "\n" in text


def hang_branch(node: ast.ExprNode, text: str) -> str:
    if is_paren_block(node, text):
        return f"\n{text}"
    return f"\n{indent(text)}"


def format_else(node: ast.ExprNode) -> str:
    if isinstance(node, ast.IfExpr) and not node.comments:
        return f" {format_if(node, multiline=True)}"
    return hang_branch(node, format_expr(node))


def hang_loop(node: ast.ExprNode, text: str) -> str:
    if is_paren_block(node, text):
        return f"\n{text}"
    if "\n" in text:
        return f"\n{indent(text)}"
    return f" {text}"


def hang_rhs(node: ast.ExprNode, text: str) -> str:
    if is_paren_block(node, text):
        return f"\n{text}"
    if node.comments or ("\n" in text and isinstance(node, (ast.IfExpr, ast.LoopExpr))):
        return f"\n{indent(text)}"
    return f" {text}"


#
# Patterns and type specifiers
#


def format_pattern(node: ast.PatternNode) -> str:
    match node:
        case ast.WildcardPattern():
            return "_"
        case ast.BindPattern():
            return node.name
        case ast.LiteralPattern():
            return format_expr(node.value)
        case ast.CasePattern():
            fields = [format_field_pattern(f) for f in node.fields]
            suffix = f" {braces(fields, node.trailing_comma)}" if fields else ""
            return f"{node.type}::{node.case}{suffix}"
        case ast.StructPattern():
            fields = braces(
                [format_field_pattern(f) for f in node.fields], node.trailing_comma
            )
            return fields if node.type is None else f"{node.type} {fields}"


def format_field_pattern(node: ast.FieldPattern) -> str:
    if node.pattern is None:
        return node.name
    return f"{node.name} = {format_pattern(node.pattern)}"


def format_type(node: ast.TypeNode) -> str:
    match node:
        case ast.IdType():
            return node.name + format_type_arguments(
                node.arguments, node.arguments_trailing_comma
            )
        case ast.PrimitiveType():
            return node.name
        case ast.ArrayType():
            length = "" if node.length is None else str(node.length.value)
            return f"[{length}]{format_type(node.element)}"
        case ast.RecordType():
            return braces([format_param(p) for p in node.fields], node.trailing_comma)
        case ast.PtrType():
            return f"{PTR_SIGILS[node.kind]}{format_type(node.target)}"


def format_type_arguments(nodes: tuple[ast.TypeNode, ...], trailing_comma: bool) -> str:
    if not nodes:
        return ""
    return listed("<", [format_type(n) for n in nodes], ">", trailing_comma)


#
# Lists, comments, and literals
#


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


def float_literal(node: ast.FloatExpr) -> str:
    if math.isfinite(node.value):
        return repr(node.value)
    span = node.loc.span
    raw = node.loc.source.text.encode("utf-8")[span.beg.offset : span.end.offset]
    return raw.decode("utf-8")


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


PTR_SIGILS: dict[vocab.PtrKind, str] = {"strong": "&", "weak": "^", "raw": "*"}
SELF_PARAMS: dict[vocab.SelfKind, str] = {
    "value": "self",
    "strong": "&self",
    "raw": "*self",
}
ESCAPES: dict[str, str] = {
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\0": "\\0",
    "\\": "\\\\",
    '"': '\\"',
}
