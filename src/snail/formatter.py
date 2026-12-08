"""Snail source from its syntax tree, in the one layout each form has.

There is no line width. A list written with a trailing comma goes one item per
line, each with its comma; cases or arms written with a bar before the first go
one per line after a bar; any other list stays on one line. A def's body, and
the body and branches of a let, an if or a `;` that is itself a body, start
lines of their own; a let, an if or a `;` within a line stays on it. A comment
block goes on lines of its own, above the node that holds it.
"""

from collections.abc import Sequence

from . import ast, vocab

__all__ = ["format_module"]


#
# Public API
#


def format_module(module: ast.Module) -> str:
    """A module's source: its comments, its clauses, then its items, with a
    blank line between each two."""
    sections = (
        "\n".join(comment_line(line) for line in module.comments),
        clauses(module),
        *(item(node) for node in module.items),
    )
    text = "\n\n".join(section for section in sections if section)
    return text + "\n" if text else ""


#
# Modules and definitions
#


def clauses(module: ast.Module) -> str:
    """The export clause, then the import clause with a group on each line."""
    lines = [f"export {braces(e.names, e.trailing_comma)}" for e in module.exports]
    if module.imports:
        groups = (
            f"{i.module} {braces(i.names, i.trailing_comma)}" for i in module.imports
        )
        lines.append(f"import {{\n{indent('\n'.join(groups))}\n}}")
    return "\n".join(lines)


def item(node: ast.Struct | ast.Enum | ast.Trait | ast.Impl | ast.Constant) -> str:
    match node:
        case ast.Struct():
            text = struct(node)
        case ast.Enum():
            text = enum(node)
        case ast.Trait():
            text = trait(node)
        case ast.Impl():
            text = impl(node)
        case ast.Constant():
            text = f"const {node.name}: {type_(node.type)} = {inline(node.value)}"
    return commented(node.comments, text)


def struct(node: ast.Struct) -> str:
    head = f"struct {node.name}{formals(node.formals, node.formals_trailing_comma)}"
    fields = [field(f) for f in node.field_list]
    body = f" {braces(fields, node.field_list_trailing_comma)}" if fields else ""
    return head + body + derives(node.derives, node.derives_trailing_comma)


def enum(node: ast.Enum) -> str:
    head = f"enum {node.name}{formals(node.formals, node.formals_trailing_comma)} ="
    cases = bars([(c.comments, enum_case(c)) for c in node.cases], node.leading_bar)
    return head + cases + derives(node.derives, node.derives_trailing_comma)


def enum_case(node: ast.EnumCase) -> str:
    fields = [field(f) for f in node.fields]
    return node.name + (f" {braces(fields, node.trailing_comma)}" if fields else "")


def field(node: ast.Field) -> str:
    return commented(node.comments, param(node.declaration))


def derives(traits: tuple[ast.IdType, ...], trailing_comma: bool) -> str:
    """`derive(...)` on a line of its own, after the struct or enum."""
    if not traits:
        return ""
    return "\nderive" + listed("(", [type_(t) for t in traits], ")", trailing_comma)


def trait(node: ast.Trait) -> str:
    supers = " + ".join(type_(t) for t in node.supers)
    return f"trait {node.name}" + (f": {supers}" if supers else "") + members(node.body)


def impl(node: ast.Impl) -> str:
    head = f"for{formals(node.formals, node.formals_trailing_comma)}\n"
    trait = f": {type_(node.trait)}" if node.trait is not None else ""
    text = f"impl {type_(node.type)}{trait}" + members(node.def_list)
    return head + text if node.formals else text


def members(defs: tuple[ast.Def, ...]) -> str:
    """A trait's or an impl's defs, after its `=`, with a blank line between
    each two."""
    return f" =\n{indent('\n\n'.join(def_(d) for d in defs))}" if defs else ""


def def_(node: ast.Def) -> str:
    text = signature(node)
    if node.link_name is not None:
        text = f"extern {text} from {string_literal(node.link_name)}"
    elif node.body is not None:
        text += " =" + hang(body(node.body))
    return commented(node.comments, text)


def signature(node: ast.Def) -> str:
    params = (["self"] if node.has_self else []) + [param(p) for p in node.params]
    returns = f" -> {type_(node.return_type)}" if node.return_type is not None else ""
    return (
        f"def {node.name}{formals(node.formals, node.formals_trailing_comma)}"
        + listed("(", params, ")", node.params_trailing_comma)
        + returns
    )


def formals(nodes: tuple[ast.Formal, ...], trailing_comma: bool) -> str:
    return listed("<", [formal(f) for f in nodes], ">", trailing_comma) if nodes else ""


def formal(node: ast.Formal) -> str:
    if node.type is not None:
        return f"{node.name}: {type_(node.type)}"
    bounds = " + ".join(type_(b) for b in node.bounds)
    return f"{node.name}: {bounds}" if bounds else node.name


def param(node: ast.Param) -> str:
    return f"{node.name}: {type_(node.type)}"


#
# Bodies
#


def body(node: ast.Expr) -> str:
    """An expression that starts a line, below its comments."""
    match node:
        case ast.LetExpr():
            text = f"{let(node)} in\n{body(node.body)}"
        case ast.IfExpr():
            text = f"if {inline(node.condition)} then" + hang(body(node.consequence))
            text += "\nelse" + else_branch(node.alternative)
        case ast.SequenceExpr():
            text = f"{body(node.left)};\n{body(node.right)}"
        case _:
            text = inline(node)
    return commented(node.comments, text)


def else_branch(alternative: ast.Expr) -> str:
    """What follows `else`: an `if` on the same line, so that a chain of them
    reads as one."""
    text = body(alternative)
    if isinstance(alternative, ast.IfExpr) and not alternative.comments:
        return f" {text}"
    return hang(text)


def hang(text: str) -> str:
    """A body after the `=` or the `then` that ends a line: on that line when
    it is one line, else indented below it."""
    return f"\n{indent(text)}" if "\n" in text else f" {text}"


#
# Expressions
#


def inline(node: ast.Expr) -> str:
    """An expression within a line. Only a list written one item per line
    breaks it."""
    match node:
        case ast.IntExpr():
            return str(node.value)
        case ast.FloatExpr():
            return repr(node.value)
        case ast.StringExpr():
            return string_literal(node.value)
        case ast.BoolExpr():
            return "true" if node.value else "false"
        case ast.LidExpr():
            return node.name
        case ast.ParenExpr():
            return "()" if node.value is None else f"({inline(node.value)})"
        case ast.LetExpr():
            return f"{let(node)} in {inline(node.body)}"
        case ast.IfExpr():
            branches = f"{inline(node.consequence)} else {inline(node.alternative)}"
            return f"if {inline(node.condition)} then {branches}"
        case ast.SequenceExpr():
            return f"{inline(node.left)}; {inline(node.right)}"
        case ast.MatchExpr():
            arms = [(a.comments, match_arm(a)) for a in node.arms]
            return f"match {inline(node.value)} with" + bars(arms, node.leading_bar)
        case ast.LambdaExpr():
            params = [lambda_param(p) for p in node.params]
            head = listed("|", params, "|", node.params_trailing_comma)
            return f"{head} {inline(node.body)}"
        case _:
            return value(node)


def value(node: ast.Expr) -> str:
    """What builds a value out of others, or reads one out of a value."""
    match node:
        case ast.ArrayExpr():
            elements = [inline(e) for e in node.elements]
            return listed("[", elements, "]", node.trailing_comma)
        case ast.RecordExpr():
            return braces([record_field(f) for f in node.fields], node.trailing_comma)
        case ast.ConstructionExpr():
            fields = [record_field(f) for f in node.fields]
            return f"{type_(node.type)} {braces(fields, node.trailing_comma)}"
        case ast.CaseExpr():
            fields = [record_field(f) for f in node.fields]
            written = f" {braces(fields, node.trailing_comma)}" if fields else ""
            return f"{type_(node.type)}.{node.case}{written}"
        case ast.FmtExpr():
            pieces = [format_literal(node.pieces), *map(inline, node.arguments)]
            return "fmt" + listed("(", pieces, ")", node.trailing_comma)
        case ast.ConversionExpr():
            return f"{node.type.name}({inline(node.value)})"
        case ast.IndexExpr():
            return f"{inline(node.receiver)}[{inline(node.index)}]"
        case ast.DotExpr():
            return f"{inline(node.receiver)}.{node.member}"
        case ast.DerefExpr():
            return f"{inline(node.receiver)}.*"
        case _:
            return operation(node)


def operation(node: ast.Expr) -> str:
    """A call, or an operator."""
    match node:
        case ast.CallExpr():
            return inline(node.callee) + arguments(
                node.arguments, node.arguments_trailing_comma
            )
        case ast.MethodCallExpr():
            types = type_arguments(
                node.type_arguments, node.type_arguments_trailing_comma
            )
            calls = f"{inline(node.receiver)}.{node.method}" + (
                f"::{types}" if types else ""
            )
            return calls + arguments(node.arguments, node.arguments_trailing_comma)
        case ast.StaticMethodCallExpr():
            types = type_arguments(
                node.type_arguments, node.type_arguments_trailing_comma
            )
            calls = f"{type_(node.receiver)}.{node.method}{types}"
            return calls + arguments(node.arguments, node.arguments_trailing_comma)
        case ast.UnaryExpr():
            return f"{node.operator}{inline(node.operand)}"
        case ast.BinaryExpr():
            return f"{inline(node.left)} {node.operator} {inline(node.right)}"
        case _:
            raise NotImplementedError(type(node).__name__)


def let(node: ast.LetExpr) -> str:
    """A let up to its `in`."""
    annotation = f": {type_(node.type)}" if node.type is not None else ""
    return f"let {pattern(node.pattern)}{annotation} = {inline(node.init)}"


def match_arm(node: ast.MatchArm) -> str:
    return f"{pattern(node.pattern)} -> {inline(node.body)}"


def lambda_param(node: ast.LambdaParam) -> str:
    return node.name + (f": {type_(node.type)}" if node.type is not None else "")


def record_field(node: ast.RecordField) -> str:
    return f"{node.name} = {inline(node.value)}"


def arguments(nodes: tuple[ast.Expr, ...], trailing_comma: bool) -> str:
    return listed("(", [inline(n) for n in nodes], ")", trailing_comma)


#
# Patterns and type specifiers
#


def pattern(node: ast.Pattern) -> str:
    match node:
        case ast.WildcardPattern():
            return "_"
        case ast.BindPattern():
            return node.name
        case ast.LiteralPattern():
            return inline(node.value)
        case ast.CasePattern():
            fields = [field_pattern(f) for f in node.fields]
            written = f" {braces(fields, node.trailing_comma)}" if fields else ""
            return f"{node.type}.{node.case}{written}"
        case ast.StructPattern():
            fields = braces(
                [field_pattern(f) for f in node.fields], node.trailing_comma
            )
            return fields if node.type is None else f"{node.type} {fields}"
        case _:
            raise NotImplementedError(type(node).__name__)


def field_pattern(node: ast.FieldPattern) -> str:
    return (
        node.name if node.pattern is None else f"{node.name} = {pattern(node.pattern)}"
    )


def type_(node: ast.Type) -> str:
    match node:
        case ast.IdType():
            return node.name + type_arguments(
                node.arguments, node.arguments_trailing_comma
            )
        case ast.PrimitiveType():
            return node.name
        case ast.ArrayType():
            return array_type(node)
        case ast.RecordType():
            return braces([param(p) for p in node.fields], node.trailing_comma)
        case ast.FnType():
            params = listed(
                "(", [type_(p) for p in node.params], ")", node.params_trailing_comma
            )
            return f"Fn{params} -> {type_(node.result)}"
        case ast.BoxType():
            return f"&{type_(node.element)}"
        case ast.Const():
            return str(node.value)
        case _:
            raise NotImplementedError(type(node).__name__)


def array_type(node: ast.ArrayType) -> str:
    """`Arr<T, n>`, or `Span<T>` without a length."""
    if node.length is None:
        return f"Span{type_arguments((node.element,), node.arguments_trailing_comma)}"
    written = (node.element, node.length)
    return f"Arr{type_arguments(written, node.arguments_trailing_comma)}"


def type_arguments(nodes: tuple[ast.Type, ...], trailing_comma: bool) -> str:
    return listed("<", [type_(n) for n in nodes], ">", trailing_comma) if nodes else ""


#
# Lists, comments and literals
#


def listed(
    opening: str, items: Sequence[str], closing: str, trailing_comma: bool
) -> str:
    """Items between brackets: on one line, or one per line, each with its
    comma, when the list is written with a trailing comma."""
    if trailing_comma:
        return f"{opening}\n{indent(''.join(f'{i},\n' for i in items))}{closing}"
    return opening + ", ".join(items) + closing


def braces(items: Sequence[str], trailing_comma: bool) -> str:
    """Items in braces, a space inside each brace when they are on one line."""
    if items and not trailing_comma:
        return f"{{ {', '.join(items)} }}"
    return listed("{", items, "}", trailing_comma)


def bars(items: Sequence[tuple[tuple[str, ...], str]], leading_bar: bool) -> str:
    """Cases or arms after the `=` or `with` that ends a line, each below its
    comments: one per line after a bar, or on that line between bars."""
    if leading_bar:
        return "".join(f"\n{commented(c, f'| {text}')}" for c, text in items)
    return " " + " | ".join(text for _, text in items)


def indent(text: str) -> str:
    return "\n".join(f"    {line}" if line else line for line in text.split("\n"))


def commented(comments: tuple[str, ...], text: str) -> str:
    return "\n".join((*(comment_line(line) for line in comments), text))


def comment_line(line: str) -> str:
    return f"# {line}" if line else "#"


def string_literal(text: str) -> str:
    return '"' + "".join(ESCAPES.get(c, c) for c in text) + '"'


def format_literal(pieces: tuple[str, ...]) -> str:
    """A format's literal: its pieces with their braces doubled, and a hole
    between each two."""
    doubled = (piece.replace("{", "{{").replace("}", "}}") for piece in pieces)
    return string_literal("{}".join(doubled))


ESCAPES = {value: f"\\{letter}" for letter, value in vocab.STRING_ESCAPES.items()}
