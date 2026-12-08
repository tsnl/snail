"""Snail source from its syntax tree, in the one layout each form has.

There is no line width. A list written with a trailing comma goes one item per
line, each with its comma; any other list stays on one line. A block with
statements goes over lines of its own, a statement to each and its value last;
a block with only a value stays on its line, unless the value is over lines or
below a comment. A def's body follows its `=`, and an `else` the brace before
it. A comment block goes on lines of its own, above the node that holds it.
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
    lines: list[str] = []
    if module.exports:
        names = [n.name for n in module.exports]
        lines.append(f"export {braces(names, module.exports_trailing_comma)}")
    if module.imports:
        groups = (import_group(i) for i in module.imports)
        lines.append(f"import {{\n{indent('\n'.join(groups))}\n}}")
    return "\n".join(lines)


def import_group(node: ast.Import) -> str:
    names = braces([n.name for n in node.names], node.trailing_comma)
    return commented(node.comments, f"{node.module} {names}")


def item(node: ast.Item) -> str:
    match node:
        case ast.Struct():
            text = struct(node)
        case ast.Enum():
            text = enum(node)
        case ast.Trait():
            text = trait(node)
        case ast.Impl():
            text = impl(node)
        case ast.Def():
            text = def_(node)
        case ast.Constant():
            text = f"def {node.name}: {inline(node.type)} = {inline(node.value)};"
    return commented(node.comments, text)


def struct(node: ast.Struct) -> str:
    fields = [field(f) for f in node.fields]
    written = braces(fields, node.fields_trailing_comma)
    return f"{type_head(node)} := struct {written};"


def enum(node: ast.Enum) -> str:
    cases = braces([enum_case(c) for c in node.cases], node.cases_trailing_comma)
    return f"{type_head(node)} := enum {cases};"


def type_head(node: ast.Struct | ast.Enum) -> str:
    """`def Name(T: Type)`, the def that names a struct or an enum."""
    formals = [formal(f) for f in node.formals]
    params = listed("(", formals, ")", node.formals_trailing_comma) if formals else ""
    return f"def {node.name}{params}"


def enum_case(node: ast.EnumCase) -> str:
    fields = case_fields([field(f) for f in node.fields], node.trailing_comma)
    return commented(node.comments, node.name + fields)


def field(node: ast.Param) -> str:
    return commented(node.comments, param(node))


def trait(node: ast.Trait) -> str:
    supers = " + ".join(inline(t) for t in node.supers)
    head = f"def {node.name} := trait" + (f": {supers}" if supers else "")
    return f"{head} {members(node.members)};"


def impl(node: ast.Impl) -> str:
    implemented = f": {inline(node.trait)}" if node.trait is not None else ""
    text = f"impl {inline(node.type)}{implemented} {members(node.members)}"
    return binders(node.formals, node.formals_trailing_comma) + text


def members(defs: tuple[ast.Def, ...]) -> str:
    """A trait's or an impl's defs in braces, with a blank line between each
    two."""
    if not defs:
        return "{}"
    written = "\n\n".join(commented(d.comments, def_(d)) for d in defs)
    return f"{{\n{indent(written)}\n}}"


def def_(node: ast.Def) -> str:
    """A function or a method on its line, after its `for[..]` on one of its
    own; an extern; or a trait's method without a body."""
    params = (["self"] if node.has_self else []) + [param(p) for p in node.params]
    head = f"def {node.name}" + listed("(", params, ")", node.params_trailing_comma)
    if node.return_type is not None:
        head += f": {inline(node.return_type)}"
    if node.link_name is not None:
        return f"extern {head} from {string_literal(node.link_name)};"
    if node.body is not None:
        head += f" = {inline(node.body)}"
    return binders(node.formals, node.formals_trailing_comma) + head + ";"


def binders(nodes: tuple[ast.Formal, ...], trailing_comma: bool) -> str:
    """`for[..]` on a line of its own, before the def or impl it belongs to."""
    if not nodes:
        return ""
    return "for" + listed("[", [formal(f) for f in nodes], "]", trailing_comma) + "\n"


def formal(node: ast.Formal) -> str:
    if node.type is not None:
        return f"{node.name}: {inline(node.type)}"
    return f"{node.name}: {' + '.join(inline(b) for b in node.bounds)}"


def param(node: ast.Param) -> str:
    return f"{node.name}: {inline(node.type)}"


#
# Blocks and control
#


def block(node: ast.Block) -> str:
    """Its statements and its value each on a line of its own, below their
    comments; or `{ value }` when all it holds is a value on one line."""
    lines = [statement(s) for s in node.statements]
    if node.value is not None:
        lines.append(commented(node.value.comments, inline(node.value)))
    if not lines:
        return "{}"
    if node.statements or "\n" in lines[0]:
        return f"{{\n{indent('\n'.join(lines))}\n}}"
    return f"{{ {lines[0]} }}"


def statement(node: ast.LetStatement | ast.ExprStatement) -> str:
    match node:
        case ast.LetStatement():
            annotation = f": {inline(node.type)}" if node.type is not None else ""
            text = f"let {pattern(node.pattern)}{annotation} = {inline(node.init)};"
        case ast.ExprStatement():
            text = f"{inline(node.expr)};"
    return commented(node.comments, text)


def if_(node: ast.IfExpr) -> str:
    """An `if` with each `else` after the brace before it."""
    text = f"if ({inline(node.condition)}) {block(node.consequence)}"
    if node.alternative is None:
        return text
    return f"{text} else {inline(node.alternative)}"


def match_(node: ast.MatchExpr) -> str:
    arms = [match_arm(a) for a in node.arms]
    return f"match ({inline(node.value)}) {braces(arms, node.trailing_comma)}"


def match_arm(node: ast.MatchArm) -> str:
    text = f"{pattern(node.pattern)} => {inline(node.body)}"
    return commented(node.comments, text)


#
# Expressions
#


def inline(node: ast.Expr) -> str:
    """An expression within a line. Only a block over lines, or a list written
    one item per line, breaks it."""
    match node:
        case ast.IntExpr():
            return str(node.value)
        case ast.FloatExpr():
            return repr(node.value)
        case ast.StringExpr():
            return string_literal(node.value)
        case ast.BoolExpr():
            return "true" if node.value else "false"
        case ast.NameExpr():
            return node.name
        case ast.ParenExpr():
            return "()" if node.value is None else f"({inline(node.value)})"
        case ast.Block():
            return block(node)
        case ast.IfExpr():
            return if_(node)
        case ast.MatchExpr():
            return match_(node)
        case ast.LambdaExpr():
            params = [lambda_param(p) for p in node.params]
            head = listed("|", params, "|", node.params_trailing_comma)
            return f"{head} {inline(node.body)}"
        case _:
            return value(node)


def value(node: ast.Expr) -> str:
    """What builds a value out of others, and the type of such a value."""
    match node:
        case ast.ArrayExpr():
            elements = [inline(e) for e in node.elements]
            return listed("[", elements, "]", node.trailing_comma)
        case ast.RecordExpr():
            return braces([record_field(f) for f in node.fields], node.trailing_comma)
        case ast.RecordType():
            return braces([param(p) for p in node.fields], node.trailing_comma)
        case ast.ConstructionExpr():
            fields = [record_field(f) for f in node.fields]
            return f"{inline(node.type)} {braces(fields, node.trailing_comma)}"
        case ast.CaseExpr():
            fields = [record_field(f) for f in node.fields]
            return f".{node.case}{case_fields(fields, node.trailing_comma)}"
        case ast.FmtExpr():
            pieces = [format_literal(node.pieces), *map(inline, node.arguments)]
            return "fmt" + listed("(", pieces, ")", node.trailing_comma)
        case ast.FnType():
            params = [inline(p) for p in node.params]
            written = listed("(", params, ")", node.params_trailing_comma)
            return f"Fn{written} -> {inline(node.result)}"
        case _:
            return operation(node)


def operation(node: ast.Expr) -> str:
    """A call, a read out of a value, or an operator."""
    match node:
        case ast.CallExpr():
            return inline(node.callee) + arguments(
                node.arguments, node.arguments_trailing_comma
            )
        case ast.MethodCallExpr():
            return f"{inline(node.receiver)}.{node.method}" + arguments(
                node.arguments, node.arguments_trailing_comma
            )
        case ast.IndexExpr():
            return f"{inline(node.receiver)}[{inline(node.index)}]"
        case ast.DotExpr():
            return f"{inline(node.receiver)}.{node.member}"
        case ast.DerefExpr():
            return f"{inline(node.receiver)}.*"
        case ast.UnaryExpr():
            return f"{node.operator}{inline(node.operand)}"
        case ast.BinaryExpr():
            return f"{inline(node.left)} {node.operator} {inline(node.right)}"
        case _:
            raise NotImplementedError(type(node).__name__)


def lambda_param(node: ast.LambdaParam) -> str:
    return node.name + (f": {inline(node.type)}" if node.type is not None else "")


def record_field(node: ast.RecordField) -> str:
    return f"{node.name} = {inline(node.value)}"


def arguments(nodes: tuple[ast.Expr, ...], trailing_comma: bool) -> str:
    return listed("(", [inline(n) for n in nodes], ")", trailing_comma)


#
# Patterns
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
            written = case_fields(fields, node.trailing_comma)
            return f"{node.type or ''}.{node.case}{written}"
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


#
# Lists, comments and literals
#


def listed(
    opening: str,
    items: Sequence[str],
    closing: str,
    trailing_comma: bool,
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


def case_fields(items: Sequence[str], trailing_comma: bool) -> str:
    """A case's fields in braces after it, or nothing: a case with no fields
    has no braces."""
    return f" {braces(items, trailing_comma)}" if items else ""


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
