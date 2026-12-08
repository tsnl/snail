"""Type every declaration, where it is written.

One walk of a body, `Body`, visits each expression's parts and hands their
types to the typer (typer.py), which answers the expression's type; the walk
builds the typed expression from the answer. Every method is typed once,
whether or not `main` reaches it, with each type parameter standing for
nothing: an error is reported for every type the method could be called at.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from . import ast, hir, types
from .feedback import UserError
from .scopes import (
    BUILTIN_TYPE_NAMES,
    GENERIC_TYPE_NAMES,
    PRIMITIVES,
    Builtin,
    Cast,
    Context,
    Home,
    Method,
    Scope,
    declared_method,
    function_method,
    module_of,
    require_unique_names,
    resolve_result_type,
    resolve_type,
    rigid_declared_type,
    signature_scope,
)
from .typer import (
    Callee,
    Head,
    Parts,
    Typer,
    WrittenCase,
    boxed_hint,
    element_hint,
    expect_type,
    is_literal,
    lambda_hint,
    literal_value,
    record_hints,
)

__all__ = ["lower"]


#
# Public API
#


def lower(context: Context) -> hir.Program:
    program = Program(context)
    for module in context.modules.values():
        for constant in module.node.constants:
            program.lower_constant(module, constant)
    for module in context.modules.values():
        for node in module.node.definitions:
            if not isinstance(node, ast.Impl):
                program.lower_declaration(module, node)
    for impl in context.impls:
        program.lower_impl(impl)
    for module in context.modules.values():
        program.lower_functions(module)
    return hir.Program(program.functions, program.constants)


#
# Declarations
#


@dataclass
class Program:
    """The methods and the values of consts typed so far."""

    context: Context
    functions: dict[ast.Def, hir.Function] = field(
        default_factory=dict[ast.Def, hir.Function]
    )
    constants: dict[ast.Constant, hir.Expr] = field(
        default_factory=dict[ast.Constant, hir.Expr]
    )

    def lower_constant(self, module: types.Module, node: ast.Constant) -> None:
        """For now a const's value is a literal, and its type is Pod, so the
        value is its bytes and nothing else."""
        type_ = self.constant_type(module, node.type)
        if not is_constant(node.value):
            only = "a const is a literal: a number, or an array or a record of literals"
            raise UserError(node.value.loc, "not-constant", only)
        body = Body(Typer(self.context, module), module.visible, {})
        self.constants[node] = body.expr_of_type(node.value, type_)

    def constant_type(self, module: types.Module, written: ast.Expr) -> types.Type:
        context = self.context
        type_ = context.resolve_bounded_type(written, module.visible)
        if not context.implements(type_, context.prelude_trait("Pod")):
            message = f"a const is Pod, and {types.describe(type_)} is not"
            raise UserError(written.loc, "not-pod", message)
        return type_

    def lower_declaration(
        self, module: types.Module, node: ast.Struct | ast.Enum | ast.Trait
    ) -> None:
        match node:
            case ast.Struct() | ast.Enum():
                self.require_declared_type_holds(module, node)
            case ast.Trait():
                self.lower_trait(module, node)

    def require_declared_type_holds(
        self, module: types.Module, node: ast.Struct | ast.Enum
    ) -> None:
        """A struct's or an enum's fields at its type parameters: their types'
        bounds hold, and the type has a size."""
        context, type_ = self.context, rigid_declared_type(module, node)
        written = (
            node.fields
            if isinstance(node, ast.Struct)
            else tuple(f for c in node.cases for f in c.fields)
        )
        for f, held in zip(written, context.held_fields(type_), strict=True):
            context.require_type_bounds(held.type, f.declaration.type.loc)
        context.layout(type_)

    def lower_trait(self, module: types.Module, node: ast.Trait) -> None:
        trait = module.visible[node.name]
        assert isinstance(trait, types.TraitDecl)
        for d in node.members:
            self.functions[d] = self.lower_def(trait, d)

    def lower_impl(self, impl: types.ImplDecl) -> None:
        context, node = self.context, impl.node
        context.require_type_bounds(impl.head, node.type.loc)
        Typer(context, impl.module).visit_impl(impl)
        for d in node.members:
            self.functions[d] = self.lower_def(impl, d)

    def lower_functions(self, module: types.Module) -> None:
        for d in module.node.functions:
            self.functions[d] = self.lower_def(module, d)

    def lower_def(self, home: Home, node: ast.Def) -> hir.Function:
        context, scope = self.context, signature_scope(home, node)
        typer, resolve = Typer(context, module_of(home)), context.resolve_bounded_type
        method = declared_method(home, node)
        receiver = (
            (hir.Parameter(loc=node.loc, name="self", type=method.receiver),)
            if node.has_self
            else ()
        )
        require_unique_names(tuple((p.name, p.loc) for p in node.params), "parameter")
        written = tuple(
            hir.Parameter(loc=p.loc, name=p.name, type=resolve(p.type, scope))
            for p in node.params
        )
        result = resolve_result_type(node, scope, resolve)
        if isinstance(home, types.ImplDecl) and home.trait is not None:
            declared = (tuple(p.type for p in written), result)
            typer.require_trait_signature(home, node, scope, declared)
        parameters = receiver + written
        body = None
        if node.body is not None:
            values = {p.name: p.type for p in parameters}
            typed = Body(typer, scope, values)
            body = typed.expr_of_type(node.body, result)
        return hir.Function(
            loc=node.loc,
            name=method.name,
            parameters=parameters,
            result=result,
            body=body,
        )


#
# Expressions
#


@dataclass(frozen=True)
class Body:
    """The walk of one body. It visits the parts of each expression, then
    hands their types to the typer. `values` is the type of each name a
    value has here."""

    typer: Typer
    scope: Scope
    values: Mapping[str, types.Type]

    def expr_of_type(self, node: ast.Expr, required: types.Type | None) -> hir.Expr:
        value = self.expr(node, required)
        if required is not None:
            expect_type(required, value.type, node.loc)
        return value

    def expr(self, node: ast.Expr, expected: types.Type | None = None) -> hir.Expr:
        """A typed expression. `expected` is only a hint: a literal takes
        its type from it."""
        loc = node.loc
        match node:
            case ast.BoolExpr(value=value):
                return hir.Literal(loc=loc, type=types.BOOL, value=value)
            case ast.IntExpr() | ast.FloatExpr() | ast.UnaryExpr() if is_literal(node):
                return self.number_literal(node, expected)
            case ast.StringExpr(value=value):
                return hir.Literal(loc=loc, type=types.TEXT, value=value)
            case ast.NameExpr():
                return self.name_expr(node)
            case ast.ParenExpr(value=None):
                return hir.Literal(loc=loc, type=types.UNIT, value=None)
            case ast.ParenExpr(value=value) if value is not None:
                return self.expr(value, expected)
            case ast.Block():
                return self.block(node, expected)
            case ast.IfExpr():
                return self.if_expr(node, expected)
            case ast.UnaryExpr(operator="&"):
                return self.box_expr(node, expected)
            case ast.UnaryExpr():
                return self.unary_expr(node)
            case ast.DerefExpr():
                return self.deref_expr(node)
            case ast.BinaryExpr(operator="and" | "or"):
                return self.logical_expr(node)
            case ast.BinaryExpr():
                return self.binary_expr(node)
            case ast.FmtExpr():
                return self.fmt_expr(node)
            case ast.ArrayExpr():
                return self.array_expr(node, expected)
            case ast.RecordExpr():
                return self.record_expr(node, expected)
            case ast.ConstructionExpr():
                return self.construction_expr(node, expected)
            case ast.CaseExpr():
                case = WrittenCase(node.loc, None, node.case, node.fields)
                return self.case_expr(case, None, expected)
            case ast.LambdaExpr():
                return self.lambda_expr(node, expected)
            case ast.CallExpr():
                return self.call_expr(node, expected)
            case ast.MatchExpr():
                return self.match_expr(node, expected)
            case ast.DotExpr():
                return self.dot_expr(node, expected)
            case ast.IndexExpr():
                return self.index_expr(node)
            case ast.MethodCallExpr():
                return self.method_call_expr(node, expected)
            case ast.RecordType() | ast.FnType():
                raise UserError(node.loc, "not-a-value", "a type is not a value")
            case _:
                raise NotImplementedError()

    #
    # Literals, names and operators
    #

    def number_literal(self, node: ast.Expr, expected: types.Type | None) -> hir.Expr:
        value = literal_value(node)
        assert value is not None
        type_ = self.typer.visit_number(node, value, expected)
        return hir.Literal(loc=node.loc, type=type_, value=value)

    def name_expr(self, node: ast.NameExpr) -> hir.Expr:
        """A local, a const parameter, or a const. A local's name hides
        every other."""
        name, loc, module = node.name, node.loc, self.typer.module
        found = self.scope.get(name)
        declared = module.constants.get(name)
        if name in self.values:
            return hir.Local(loc=loc, type=self.values[name], name=name)
        if isinstance(found, types.ParamType) and found.const:
            return hir.ConstParameter(loc=loc, type=types.USIZE, name=name)
        if declared is not None:
            type_ = resolve_type(declared.node.type, declared.module.visible)
            return hir.Constant(loc=loc, type=type_, declaration=declared)
        if name in module.functions:
            message = f"{name} is a function: call it, as in {name}(..)"
            raise UserError(loc, "not-a-value", message)
        if found is not None or name in BUILTIN_TYPE_NAMES:
            raise UserError(loc, "not-a-value", f"{name} is a type, not a value")
        raise UserError(loc, "missing-symbol", f"unknown name {name!r}")

    def head(self, node: ast.Expr) -> Head:
        """What a receiver or a construction is headed by when it is no
        value: a type, a generic struct or enum by its name alone, whose
        arguments may yet be inferred, or a trait. A local's name hides
        every other, and only a generic type's name makes a call a type:
        `u32(x)` converts a value, where `Span(u32)` is a type."""
        match node:
            case ast.NameExpr(name=name) if not self.names_value(name):
                found = self.scope.get(name)
                if isinstance(found, types.TraitDecl) or (
                    isinstance(found, types.StructDecl | types.EnumDecl)
                    and found.node.formals
                ):
                    return found
                if found is None and name not in BUILTIN_TYPE_NAMES:
                    raise UserError(
                        node.loc, "missing-symbol", f"unknown name {name!r}"
                    )
                return self.resolve_type(node)
            case ast.CallExpr(callee=ast.NameExpr(name=name)) if self.names_generic(
                name
            ):
                return self.resolve_type(node)
            case _:
                return None

    def names_generic(self, name: str) -> bool:
        """Whether a call of the name is a type with its arguments."""
        found = self.scope.get(name)
        return not self.names_value(name) and (
            name in GENERIC_TYPE_NAMES
            or isinstance(found, types.StructDecl | types.EnumDecl)
        )

    def names_value(self, name: str) -> bool:
        """A local, a const parameter, a const, or a function, which is no
        value but is called by its name."""
        found, module = self.scope.get(name), self.typer.module
        return (
            name in self.values
            or (isinstance(found, types.ParamType) and found.const)
            or name in module.constants
            or name in module.functions
        )

    def box_expr(self, node: ast.UnaryExpr, expected: types.Type | None) -> hir.Expr:
        operand = self.expr(node.operand, boxed_hint(expected))
        type_ = self.typer.visit_box_expr(node, operand.type)
        return hir.Box(loc=node.loc, type=type_, operand=operand)

    def unary_expr(self, node: ast.UnaryExpr) -> hir.Expr:
        operand = self.expr(node.operand)
        operation = self.typer.visit_unary_expr(node, operand.type)
        return hir.Operation(
            loc=node.loc,
            type=operation.type,
            template=operation.template,
            operands=(operand,),
        )

    def deref_expr(self, node: ast.DerefExpr) -> hir.Expr:
        receiver = self.expr(node.receiver)
        type_ = self.typer.visit_deref_expr(node, receiver.type)
        return hir.Deref(loc=node.loc, type=type_, operand=receiver)

    def logical_expr(self, node: ast.BinaryExpr) -> hir.Expr:
        """`a and b` is `if (a) { b } else { false }`, and `a or b` is
        `if (a) { true } else { b }`: the right side runs only when it
        decides."""
        left = self.expr(node.left, types.BOOL)
        right = self.expr(node.right, types.BOOL)
        type_ = self.typer.visit_logical_expr(node, left.type, right.type)
        decided = hir.Literal(loc=node.loc, type=type_, value=node.operator == "or")
        sides = (right, decided) if node.operator == "and" else (decided, right)
        return hir.If(
            loc=node.loc,
            type=type_,
            condition=left,
            consequence=sides[0],
            alternative=sides[1],
        )

    def binary_expr(self, node: ast.BinaryExpr) -> hir.Expr:
        """`0 == n`: a literal on the left takes the type of the operand
        after it, which is walked first."""
        first = literal_first(node)
        later = self.expr(node.right) if first else None
        left = self.expr(node.left, None if later is None else later.type)
        found = self.typer.binary_operation(node, left.type)
        if isinstance(found, Method):
            call = ast.MethodCallExpr(
                loc=node.loc,
                receiver=node.left,
                method=found.node.name,
                arguments=(node.right,),
            )
            value = self.method_call(left.type, found, left, call, types.BOOL)
            expect_type(types.BOOL, value.type, node.loc)
            return value
        right = later or self.expr(node.right, left.type)
        operation = self.typer.visit_binary_expr(
            node, found, left.type, right.type, first
        )
        return hir.Operation(
            loc=node.loc,
            type=operation.type,
            template=operation.template,
            operands=(left, right),
            overflow=operation.overflow,
        )

    def conversion(self, node: ast.CallExpr, target: types.PrimitiveType) -> hir.Expr:
        value = self.expr(self.typer.conversion_operand(node, target))
        conversion = self.typer.visit_conversion(node, target, value.type)
        return hir.Operation(
            loc=node.loc,
            type=conversion.type,
            template=conversion.template,
            operands=(value,),
        )

    def fmt_expr(self, node: ast.FmtExpr) -> hir.Expr:
        arguments = tuple(self.expr(a) for a in node.arguments)
        displays = self.typer.visit_fmt_expr(node, types_of(arguments))
        return hir.Fmt(
            loc=node.loc,
            type=types.TEXT,
            pieces=node.pieces,
            displays=displays,
            arguments=arguments,
        )

    #
    # Control
    #

    def block(self, node: ast.Block, expected: types.Type | None) -> hir.Expr:
        """A block's statements in turn, each `let` binding over the ones
        after it, then its value, which is unit when it has none."""
        return self.statements(node, node.statements, expected)

    def statements(
        self,
        block: ast.Block,
        statements: tuple[ast.LetStatement | ast.ExprStatement, ...],
        expected: types.Type | None,
    ) -> hir.Expr:
        if not statements:
            return self.block_value(block, expected)
        first, rest = statements[0], statements[1:]
        if isinstance(first, ast.LetStatement):
            return self.let(block, first, rest, expected)
        return self.sequence(block, first, rest, expected)

    def block_value(self, block: ast.Block, expected: types.Type | None) -> hir.Expr:
        if block.value is None:
            return hir.Literal(loc=block.loc, type=types.UNIT, value=None)
        return self.expr(block.value, expected)

    def let(
        self,
        block: ast.Block,
        node: ast.LetStatement,
        rest: tuple[ast.LetStatement | ast.ExprStatement, ...],
        expected: types.Type | None,
    ) -> hir.Expr:
        annotation = None if node.type is None else self.resolve_type(node.type)
        init = self.expr_of_type(node.init, annotation)
        pattern = self.pattern(node.pattern, init.type)
        self.typer.visit_let_pattern(pattern, init.type)
        body = self.with_names_of(pattern).statements(block, rest, expected)
        return hir.Let(
            loc=node.loc, type=body.type, pattern=pattern, init=init, body=body
        )

    def sequence(
        self,
        block: ast.Block,
        node: ast.ExprStatement,
        rest: tuple[ast.LetStatement | ast.ExprStatement, ...],
        expected: types.Type | None,
    ) -> hir.Expr:
        first = self.expr(node.expr, types.UNIT)
        then = self.statements(block, rest, expected)
        type_ = self.typer.visit_expr_statement(node, first.type, then.type)
        return hir.Seq(loc=node.loc, type=type_, first=first, then=then)

    def if_expr(self, node: ast.IfExpr, expected: types.Type | None) -> hir.Expr:
        """An `if` with no `else` does nothing when its condition is false."""
        condition = self.expr(node.condition, types.BOOL)
        if node.alternative is None:
            consequence = self.expr(node.consequence, types.UNIT)
            alternative = hir.Literal(loc=node.loc, type=types.UNIT, value=None)
        else:
            consequence = self.expr(node.consequence, expected)
            alternative = self.expr(node.alternative, expected or consequence.type)
        type_ = self.typer.visit_if_expr(
            node, condition.type, consequence.type, alternative.type, expected
        )
        return hir.If(
            loc=node.loc,
            type=type_,
            condition=condition,
            consequence=consequence,
            alternative=alternative,
        )

    def match_expr(self, node: ast.MatchExpr, expected: types.Type | None) -> hir.Expr:
        value = self.expr(node.value)
        patterns = tuple(self.pattern(arm.pattern, value.type) for arm in node.arms)
        self.typer.visit_match_patterns(node, patterns, value.type)
        arms: list[hir.Arm] = []
        for arm, pattern in zip(node.arms, patterns, strict=True):
            first = arms[0].body.type if arms else None
            hint = first if expected is None else expected
            body = self.with_names_of(pattern).expr(arm.body, hint)
            arms.append(hir.Arm(loc=arm.loc, pattern=pattern, body=body))
        found = tuple(arm.body.type for arm in arms)
        type_ = self.typer.visit_match_expr(node, found, expected)
        return hir.Match(loc=node.loc, type=type_, value=value, arms=tuple(arms))

    #
    # Patterns
    #

    def pattern(self, pattern: ast.Pattern, subject: types.Type) -> hir.Pattern:
        """A pattern that tests something meets what a box holds, not the box."""
        typer, scope, loc = self.typer, self.scope, pattern.loc
        match pattern:
            case ast.WildcardPattern():
                return hir.Wildcard(loc=loc, type=subject)
            case ast.BindPattern(name=name):
                return hir.Bind(loc=loc, type=subject, name=name)
            case ast.LiteralPattern(value=ast.ParenExpr()):
                typer.visit_unit_pattern(pattern, subject)
                return hir.Wildcard(loc=loc, type=subject)
            case ast.LiteralPattern():
                return self.literal_pattern(pattern, unboxed(subject))
            case ast.CasePattern():
                parts = typer.visit_case_pattern(pattern, unboxed(subject), scope)
                return self.fields_pattern(pattern, parts)
            case ast.StructPattern():
                parts = typer.visit_struct_pattern(pattern, unboxed(subject), scope)
                return self.fields_pattern(pattern, parts)
            case _:
                raise NotImplementedError()

    def literal_pattern(
        self, pattern: ast.LiteralPattern, subject: types.Type
    ) -> hir.Pattern:
        literal = self.expr(pattern.value, subject)
        assert isinstance(literal, hir.Literal)
        test = self.typer.visit_literal_pattern(pattern, subject, literal.type)
        return hir.LiteralPattern(
            loc=pattern.loc, type=subject, value=literal, test=test
        )

    def fields_pattern(
        self, pattern: ast.CasePattern | ast.StructPattern, parts: Parts
    ) -> hir.Pattern:
        fields = tuple(
            self.pattern(written_pattern(f), parts.fields[index].type)
            for f, index in zip(pattern.fields, parts.chosen, strict=True)
        )
        return hir.FieldsPattern(
            loc=pattern.loc,
            type=parts.type,
            tag=parts.tag,
            chosen=parts.chosen,
            fields=fields,
        )

    def with_names_of(self, pattern: hir.Pattern) -> Body:
        """A body with the type of each name a pattern binds."""
        bound = bindings(pattern)
        require_unique_names(tuple((b.name, b.loc) for b in bound), "binding")
        return replace(self, values={**self.values, **{b.name: b.type for b in bound}})

    #
    # Aggregates
    #

    def array_expr(self, node: ast.ArrayExpr, expected: types.Type | None) -> hir.Expr:
        hint = element_hint(expected)
        elements: list[hir.Expr] = []
        for element in node.elements:
            elements.append(self.expr(element, hint))
            hint = hint or elements[0].type
        found = tuple(elements)
        type_ = self.typer.visit_array_expr(node, types_of(found), hint)
        return hir.Array(loc=node.loc, type=type_, elements=found)

    def record_expr(
        self, node: ast.RecordExpr, expected: types.Type | None
    ) -> hir.Expr:
        hints = record_hints(node, expected)
        values = tuple(self.expr(f.value, hints.get(f.name)) for f in node.fields)
        type_ = self.typer.visit_record_expr(node, types_of(values), hints)
        return self.record(node, type_, values)

    def construction_expr(
        self, node: ast.ConstructionExpr, expected: types.Type | None
    ) -> hir.Expr:
        """`Point { .. }` builds a struct, and `List.Cons { .. }` a case."""
        written = node.type
        if isinstance(written, ast.DotExpr):
            enum = self.head(written.receiver)
            if enum is not None:
                case = WrittenCase(
                    node.loc, written.receiver, written.member, node.fields
                )
                return self.case_expr(case, enum, expected)
        head = self.head(written)
        callee = self.typer.construction_callee(node, head, expected)
        written = tuple(f.value for f in node.fields)
        values, callee = self.arguments_in_turn(callee, written)
        type_ = self.typer.visit_construction_expr(node, callee, types_of(values))
        return self.record(node, type_, values)

    def record(
        self,
        node: ast.RecordExpr | ast.ConstructionExpr,
        type_: types.RecordType | types.StructType,
        values: tuple[hir.Expr, ...],
    ) -> hir.Expr:
        names = [f.name for f in self.typer.context.fields(type_)]
        chosen = tuple(names.index(f.name) for f in node.fields)
        return hir.Record(loc=node.loc, type=type_, chosen=chosen, values=values)

    def case_expr(
        self, case: WrittenCase, head: Head, expected: types.Type | None
    ) -> hir.Expr:
        callee = self.typer.case_callee(case, head, expected)
        written = tuple(f.value for f in case.fields)
        values, callee = self.arguments_in_turn(callee, written)
        parts = self.typer.visit_case_expr(case, callee, types_of(values))
        assert parts.tag is not None
        return hir.Case(
            loc=case.loc,
            type=parts.type,
            tag=parts.tag,
            chosen=parts.chosen,
            values=values,
        )

    def dot_expr(self, node: ast.DotExpr, expected: types.Type | None) -> hir.Expr:
        """A field of a value, or a case of an enum, `List.Nil`."""
        enum = self.head(node.receiver)
        if enum is not None:
            case = WrittenCase(node.loc, node.receiver, node.member, ())
            return self.case_expr(case, enum, expected)
        receiver = read_through_boxes(self.expr(node.receiver))
        index, type_ = self.typer.visit_dot_expr(node, receiver.type)
        return hir.Dot(loc=node.loc, type=type_, receiver=receiver, index=index)

    def index_expr(self, node: ast.IndexExpr) -> hir.Expr:
        receiver = read_through_boxes(self.expr(node.receiver))
        index = self.expr(node.index, types.USIZE)
        element = self.typer.visit_index_expr(node, receiver.type, index.type)
        return hir.Index(loc=node.loc, type=element, receiver=receiver, index=index)

    #
    # Closures and calls
    #

    def lambda_expr(
        self, node: ast.LambdaExpr, expected: types.Type | None
    ) -> hir.Expr:
        hint = lambda_hint(node, expected)
        parameters = self.typer.lambda_parameters(node, hint, self.scope)
        names = tuple(p.name for p in node.params)
        inner = replace(
            self, values={**self.values, **dict(zip(names, parameters, strict=True))}
        )
        body = inner.expr_of_type(node.body, hint.result if hint else None)
        type_ = self.typer.visit_lambda_expr(node, parameters, body.type)
        return hir.Lambda(loc=node.loc, type=type_, parameters=names, body=body)

    def call_expr(self, node: ast.CallExpr, expected: types.Type | None) -> hir.Expr:
        """A conversion, a function's call or a closure's: what the callee
        names says which."""
        callee = node.callee
        if isinstance(callee, ast.NameExpr) and callee.name not in self.values:
            if callee.name in PRIMITIVES:
                return self.conversion(node, PRIMITIVES[callee.name])
            function = self.typer.module.functions.get(callee.name)
            if function is not None:
                return self.function_call(node, function, expected)
        return self.closure_call(node)

    def function_call(
        self,
        node: ast.CallExpr,
        function: types.FunctionDecl,
        expected: types.Type | None,
    ) -> hir.Expr:
        call = ast.MethodCallExpr(
            loc=node.loc,
            receiver=node.callee,
            method=function.name,
            arguments=node.arguments,
        )
        return self.called(function_method(function), (), call, expected)

    def closure_call(self, node: ast.CallExpr) -> hir.Expr:
        callee = self.expr(node.callee)
        closure = self.typer.called_closure_type(node, callee.type)
        arguments = tuple(
            self.expr(a, parameter)
            for a, parameter in zip(node.arguments, closure.params, strict=True)
        )
        result = self.typer.visit_call_expr(node, closure, types_of(arguments))
        return hir.Call(loc=node.loc, type=result, callee=callee, arguments=arguments)

    def method_call_expr(
        self, node: ast.MethodCallExpr, expected: types.Type | None
    ) -> hir.Expr:
        """A method of a value, of a type, or a trait's on a value: what the
        receiver names says which."""
        typer, named = self.typer, self.head(node.receiver)
        match named:
            case None:
                receiver = self.expr(node.receiver)
                owner, found = typer.receiver_method(node, receiver.type)
                return self.method_call(owner, found, receiver, node, expected)
            case types.TraitDecl():
                call = typer.trait_call(node, named)
                receiver = self.expr(call.receiver)
                owner = receiver.type
                found = typer.find_method(owner, call.method, call.loc, named)
                return self.method_call(owner, found, receiver, call, expected)
            case types.StructDecl() | types.EnumDecl():
                # A generic type named alone has no methods.
                owner = self.resolve_type(node.receiver)
            case _:
                owner = named
        found = typer.find_method(owner, node.method, node.loc)
        return self.method_call(owner, found, None, node, expected)

    def method_call(
        self,
        owner: types.Type,
        found: Method | Builtin | Cast | None,
        receiver: hir.Expr | None,
        node: ast.MethodCallExpr,
        expected: types.Type | None,
    ) -> hir.Expr:
        """A call of the method found for the owner, its receiver read
        through each box the method is not a method of. A cast's argument is
        the type it casts to, which its builtin holds."""
        typer, loc, has_receiver = self.typer, node.loc, receiver is not None
        callee = typer.resolve_callee(owner, found, node, has_receiver)
        given = (
            () if receiver is None else (read_through_to(receiver, callee.receiver),)
        )
        match callee:
            case Cast() as cast:
                to = typer.cast_to(cast, node, has_receiver, self.scope)
                return hir.MethodCall(
                    loc=loc, type=to.result, method=to, arguments=given
                )
            case Builtin() as builtin:
                arguments = tuple(
                    self.expr(a, parameter)
                    for a, parameter in zip(node.arguments, builtin.params, strict=True)
                )
                result = typer.visit_builtin_call(node, builtin, types_of(arguments))
                return hir.MethodCall(
                    loc=loc, type=result, method=builtin, arguments=given + arguments
                )
            case method:
                return self.called(method, given, node, expected)

    def called(
        self,
        method: Method,
        given: tuple[hir.Expr, ...],
        node: ast.MethodCallExpr,
        expected: types.Type | None,
    ) -> hir.Expr:
        typer = self.typer
        callee = typer.method_callee(method, node, expected)
        arguments, callee = self.arguments_in_turn(callee, node.arguments)
        call = typer.visit_method_call(node, method, callee, types_of(arguments))
        return hir.MethodCall(
            loc=node.loc,
            type=call.result,
            method=call.method,
            type_arguments=call.type_arguments,
            arguments=given + arguments,
        )

    def arguments_in_turn(
        self, callee: Callee, nodes: tuple[ast.Expr, ...]
    ) -> tuple[tuple[hir.Expr, ...], Callee]:
        values: list[hir.Expr] = []
        for index, node in enumerate(nodes):
            values.append(self.expr(node, callee.expected_argument_type(index)))
            callee = callee.with_argument_type(index, values[-1].type, node.loc)
        return tuple(values), callee

    def resolve_type(self, node: ast.Expr) -> types.Type:
        return self.typer.context.resolve_bounded_type(node, self.scope)


def literal_first(node: ast.BinaryExpr) -> bool:
    """`0 == n`: a literal has no effects, so its type can come second."""
    return is_literal(node.left) and not is_literal(node.right)


def is_constant(node: ast.Expr) -> bool:
    """Whether an expression is a literal a const can have: a number, or an
    array or a record of such literals."""
    match node:
        case ast.ArrayExpr(elements=elements):
            return all(map(is_constant, elements))
        case ast.RecordExpr(fields=fields):
            return all(is_constant(f.value) for f in fields)
        case _:
            return is_literal(node)


def written_pattern(f: ast.FieldPattern) -> ast.Pattern:
    """`{ x }` binds the field `x` to the name `x`."""
    return f.pattern or ast.BindPattern(loc=f.loc, name=f.name)


def bindings(pattern: hir.Pattern) -> tuple[hir.Bind, ...]:
    """The names a pattern binds, in the order written."""
    match pattern:
        case hir.Bind():
            return (pattern,)
        case hir.FieldsPattern(fields=fields):
            return tuple(b for f in fields for b in bindings(f))
        case _:
            return ()


def unboxed(type_: types.Type) -> types.Type:
    while isinstance(type_, types.BoxType):
        type_ = type_.element
    return type_


def read_through_boxes(value: hir.Expr) -> hir.Expr:
    """What a value holds, read through each box around it."""
    return read_through_to(value, unboxed(value.type))


def read_through_to(value: hir.Expr, to: types.Type) -> hir.Expr:
    """A value read through each box around it until it is of a type."""
    while value.type != to:
        assert isinstance(value.type, types.BoxType)
        value = hir.Deref(loc=value.loc, type=value.type.element, operand=value)
    return value


def types_of(values: tuple[hir.Expr, ...]) -> tuple[types.Type, ...]:
    return tuple(value.type for value in values)
