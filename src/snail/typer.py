"""The type of each expression and pattern, from the types of its parts.

A visit function is handed the types of a node's parts and answers the node's
type, or what the typed tree keeps of it. It visits nothing itself: the walk
in hir_lower.py does.

Where the rules leave a choice, a node takes the type its place expects (an
annotation, a parameter, a field) and makes one up when there is none. An
operator takes two values of one type; the builtins table says whether that
type has it.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from . import ast, builtins, feedback, lir, modules, types, vocab
from .excepts import TypeCheckError
from .feedback import Loc
from .scopes import (
    Builtin,
    Cast,
    Context,
    Method,
    Scope,
    bind_type_parameters,
    head_name,
    lookup_type,
    require_unique_names,
    resolve_result_type,
    resolve_type,
    type_names_mentioned,
)

__all__ = [
    "Call",
    "Operation",
    "Parts",
    "Signature",
    "Typer",
    "WrittenCase",
    "boxed_hint",
    "element_hint",
    "expect_type",
    "is_constant",
    "is_irrefutable",
    "is_literal",
    "lambda_hint",
    "literal_first",
    "literal_value",
    "record_hints",
    "written_pattern",
]


#
# Public API
#


@dataclass(frozen=True)
class Typer:
    context: Context
    module: types.Module

    @property
    def valtype(self) -> lir.ValType:
        return self.context.pointer.valtype

    #
    # Literals and operators
    #

    def visit_number(
        self, node: ast.Expr, value: int | float, expected: types.Type | None
    ) -> types.PrimitiveType:
        if isinstance(value, float):
            type_ = types.FLOAT32 if expected == types.FLOAT32 else types.FLOAT64
            fits = builtins.float_fits(value, type_.name)
        else:
            type_ = integer_type(expected)
            fits = builtins.literal_fits(value, type_.name, self.valtype)
        if not fits:
            message = f"this literal is not a {types.describe(type_)}"
            raise TypeCheckError(node.loc, "literal-out-of-range", message)
        return type_

    def visit_unary_expr(self, node: ast.UnaryExpr, operand: types.Type) -> Operation:
        template = (
            builtins.unary(node.operator, operand.name, self.valtype)
            if isinstance(operand, types.PrimitiveType)
            else None
        )
        if template is None:
            raise undefined_operator_error(node.operator, operand, node.loc)
        return Operation(template, operand)

    def visit_box_expr(self, node: ast.UnaryExpr, operand: types.Type) -> types.BoxType:
        return types.BoxType(operand)

    def visit_deref_expr(self, node: ast.DerefExpr, receiver: types.Type) -> types.Type:
        if not isinstance(receiver, types.BoxType):
            message = f"a {types.describe(receiver)} is not one"
            raise TypeCheckError(
                node.loc, "type-mismatch", f"`.*` copies out of a box, and {message}"
            )
        return receiver.element

    def visit_logical_expr(
        self, node: ast.BinaryExpr, left: types.Type, right: types.Type
    ) -> types.Type:
        expect_type(types.BOOL, left, node.left.loc)
        expect_type(types.BOOL, right, node.right.loc)
        return types.BOOL

    def operator_call(
        self, node: ast.BinaryExpr, left: types.Type
    ) -> ast.MethodCallExpr | None:
        """`a == b` on a type with no instruction for it is `a.eq(b)`, and
        `a != b` is `a.ne(b)`, from PartialEq."""
        if self.binary_instruction(node.operator, left) is not None:
            return None
        name = OPERATOR_METHODS.get(node.operator)
        if name is None or self.find_method(left, name, node.loc) is None:
            raise undefined_operator_error(node.operator, left, node.loc)
        return ast.MethodCallExpr(
            loc=node.loc, receiver=node.left, method=name, arguments=(node.right,)
        )

    def visit_binary_expr(
        self, node: ast.BinaryExpr, left: types.Type, right: types.Type
    ) -> Operation:
        if literal_first(node):
            expect_type(right, left, node.left.loc)
        else:
            expect_type(left, right, node.right.loc)
        found = self.binary_instruction(node.operator, left)
        if found is None:
            raise undefined_operator_error(node.operator, left, node.loc)
        return Operation(found[0], types.PrimitiveType(found[1]))

    def binary_instruction(
        self, operator: vocab.BinaryOperator, type_: types.Type
    ) -> tuple[str, vocab.PrimitiveType] | None:
        if isinstance(type_, types.PrimitiveType):
            return builtins.binary(operator, type_.name, self.valtype)
        return None

    def converted(self, node: ast.CallExpr, target: types.PrimitiveType) -> ast.Expr:
        """`i64(x)`: a primitive type applied to one value converts it."""
        match node.arguments:
            case (value,):
                return value
            case _:
                message = f"{target.name} converts one value, as in {target.name}(x)"
                raise TypeCheckError(node.loc, "argument-count", message)

    def visit_conversion(
        self, node: ast.CallExpr, target: types.PrimitiveType, value: types.Type
    ) -> Operation:
        # A text and the span of its bytes are laid out alike. Nothing checks
        # that the bytes are UTF-8, so only the library may write this.
        library = modules.in_library(self.module.name)
        if target == types.TEXT and value == builtins.BYTES and library:
            return Operation(None, target)
        template = (
            builtins.conversion(value.name, target.name, self.valtype)
            if isinstance(value, types.PrimitiveType)
            else None
        )
        if template is None:
            message = (
                f"cannot convert {types.describe(value)} to {types.describe(target)}"
            )
            raise TypeCheckError(node.loc, "invalid-conversion", message)
        return Operation(template, target)

    def visit_fmt_expr(
        self, node: ast.FmtExpr, arguments: tuple[types.Type, ...]
    ) -> tuple[Method, ...]:
        holes = len(node.pieces) - 1
        if len(arguments) != holes:
            message = f"this format holds {holes} values, but {len(arguments)} follow"
            raise TypeCheckError(node.loc, "argument-count", message)
        return tuple(
            self.display_method(written, found)
            for written, found in zip(node.arguments, arguments, strict=True)
        )

    def display_method(self, node: ast.Expr, type_: types.Type) -> Method:
        trait = self.context.prelude_trait("Display")
        found = self.context.lookup_method(
            type_, "display", node.loc, self.module, trait
        )
        if not isinstance(found, Method):
            raise TypeCheckError(
                node.loc,
                "unsatisfied-bound",
                f"{types.describe(type_)} does not implement Display, which a"
                " value in a format requires",
            )
        return found

    #
    # Control
    #

    def visit_expr_statement(
        self, node: ast.ExprStatement, left: types.Type, right: types.Type
    ) -> types.Type:
        """`e; rest`: `e` is run for its effect, so it is unit."""
        if left != types.UNIT:
            raise TypeCheckError(
                node.expr.loc,
                "unused-value",
                f"this {types.describe(left)} is dropped by the `;` after it;"
                " write `let _ = ...;` to drop a value",
            )
        return right

    def visit_if_expr(
        self,
        node: ast.IfExpr,
        condition: types.Type,
        consequence: types.Type,
        alternative: types.Type | None,
        expected: types.Type | None,
    ) -> types.Type:
        """An `if` with no `else` does nothing when its condition is false,
        so its block is unit, and so is the `if`."""
        expect_type(types.BOOL, condition, node.condition.loc)
        if node.alternative is None or alternative is None:
            expect_type(types.UNIT, consequence, node.consequence.loc)
            return types.UNIT
        if expected is not None:
            expect_type(expected, consequence, node.consequence.loc)
            expect_type(expected, alternative, node.alternative.loc)
        elif consequence != alternative:
            raise TypeCheckError(
                node.loc,
                "type-mismatch",
                f"branches have types {types.describe(consequence)} and"
                f" {types.describe(alternative)}",
            )
        return consequence

    def visit_let_pattern(self, pattern: ast.Pattern, init: types.Type) -> None:
        if not self.is_exhaustive(((pattern,),), (init,)):
            message = f"this pattern does not match every {types.describe(init)}"
            raise TypeCheckError(pattern.loc, "refutable-pattern", message)

    def visit_match_patterns(self, node: ast.MatchExpr, value: types.Type) -> None:
        rows = tuple((arm.pattern,) for arm in node.arms)
        for index, arm in enumerate(node.arms):
            if not self.is_useful(rows[:index], rows[index], (value,)):
                raise TypeCheckError(
                    arm.pattern.loc,
                    "unreachable-arm",
                    "this arm never matches: the arms before it take every"
                    " value it would",
                )
        if not self.is_exhaustive(rows, (value,)):
            message = f"this match does not cover every {types.describe(value)}"
            raise TypeCheckError(node.loc, "non-exhaustive-match", message)

    def visit_match_expr(
        self,
        node: ast.MatchExpr,
        arms: tuple[types.Type, ...],
        expected: types.Type | None,
    ) -> types.Type:
        result = arms[0] if expected is None else expected
        for arm, found in zip(node.arms, arms, strict=True):
            expect_type(result, found, arm.body.loc)
        return result

    #
    # Aggregates
    #

    def visit_array_expr(
        self,
        node: ast.ArrayExpr,
        elements: tuple[types.Type, ...],
        expected: types.Type | None,
    ) -> types.ArrayType:
        hint = element_hint(expected)
        if hint is None and not elements:
            raise TypeCheckError(
                node.loc, "missing-annotation", "annotate the type of an empty array"
            )
        element = elements[0] if hint is None else hint
        for written, found in zip(node.elements, elements, strict=True):
            expect_type(element, found, written.loc)
        return types.ArrayType(element, types.LengthType(len(elements)))

    def visit_record_expr(
        self,
        node: ast.RecordExpr,
        values: tuple[types.Type, ...],
        expected: types.Type | None,
    ) -> types.RecordType:
        require_unique_names(tuple((f.name, f.loc) for f in node.fields), "field")
        hints = record_hints(node, expected)
        for f, found in zip(node.fields, values, strict=True):
            if f.name in hints:
                expect_type(hints[f.name], found, f.value.loc)
        fields = (
            types.Field(f.name, v) for f, v in zip(node.fields, values, strict=True)
        )
        return types.RecordType(tuple(sorted(fields, key=lambda f: f.name)))

    def construction_signature(
        self, node: ast.ConstructionExpr, expected: types.Type | None, scope: Scope
    ) -> Signature:
        declaration, bound = self.constructed_declaration(node.type, expected, scope)
        if not isinstance(declaration, types.StructDecl):
            raise TypeCheckError(
                node.loc, "not-a-struct", "only a struct can be constructed"
            )
        declared = tuple(f.declaration for f in declaration.node.field_list)
        if fields_differ(node.fields, declared):
            message = "construction must give exactly the declared fields"
            raise TypeCheckError(node.loc, "field-mismatch", message)
        return constructor_signature(declaration, declared, node.fields, bound)

    def visit_construction_expr(
        self,
        node: ast.ConstructionExpr,
        signature: Signature,
        values: tuple[types.Type, ...],
    ) -> types.StructType:
        type_ = signature.result_type(node.loc)
        assert isinstance(type_, types.StructType)
        self.context.require_type_bounds(type_, node.loc)
        signature.expect_argument_types(tuple(f.value for f in node.fields), values)
        return type_

    def case_signature(
        self, case: WrittenCase, expected: types.Type | None, scope: Scope
    ) -> Signature:
        declaration, bound = self.case_enum(case, expected, scope)
        found = next((c for c in declaration.node.cases if c.name == case.name), None)
        if found is None:
            message = f"{declaration.name} has no case {case.name}"
            raise TypeCheckError(case.loc, "missing-case", message)
        declared = tuple(f.declaration for f in found.fields)
        if fields_differ(case.fields, declared):
            names = ", ".join(p.name for p in declared) or "none"
            message = f"{case.name} is built from exactly its fields: {names}"
            raise TypeCheckError(case.loc, "field-mismatch", message)
        return constructor_signature(declaration, declared, case.fields, bound)

    def case_enum(
        self, case: WrittenCase, expected: types.Type | None, scope: Scope
    ) -> tuple[types.EnumDecl, Mapping[str, types.Type]]:
        """The enum a case is of: the one written, or for `.Some` the one its
        place expects."""
        if case.enum is not None:
            declaration, bound = self.constructed_declaration(
                case.enum, expected, scope
            )
            if not isinstance(declaration, types.EnumDecl):
                named = head_name(case.enum) or "this"
                message = f"{named} is not an enum"
                raise TypeCheckError(case.loc, "not-an-enum", message)
            return declaration, bound
        if not isinstance(expected, types.EnumType):
            message = (
                f"nothing here says which enum .{case.name} is a case of;"
                " write it, as in Option.Some"
            )
            raise TypeCheckError(case.loc, "missing-annotation", message)
        formals = (f.name for f in expected.declaration.node.formals)
        return expected.declaration, dict(zip(formals, expected.arguments, strict=True))

    def visit_case_expr(
        self, case: WrittenCase, signature: Signature, values: tuple[types.Type, ...]
    ) -> Parts:
        """The enum built, and the fields of the case in the order written."""
        type_ = signature.result_type(case.loc)
        assert isinstance(type_, types.EnumType)
        self.context.require_type_bounds(type_, case.loc)
        signature.expect_argument_types(tuple(f.value for f in case.fields), values)
        cases = self.context.cases(type_)
        tag = next(i for i, (name, _) in enumerate(cases) if name == case.name)
        fields = cases[tag][1]
        names = [f.name for f in fields]
        chosen = tuple(names.index(f.name) for f in case.fields)
        return Parts(type_, fields, chosen, tag)

    def constructed_declaration(
        self, written: ast.Expr, expected: types.Type | None, scope: Scope
    ) -> tuple[types.StructDecl | types.EnumDecl | None, Mapping[str, types.Type]]:
        """The struct or enum a construction names, and its type arguments
        where they are written or expected. A type parameter says nothing."""
        found = scope.get(written.name) if isinstance(written, ast.NameExpr) else None
        type_ = None if found is None else named_without_arguments(found, expected)
        if type_ is None:
            type_ = self.context.resolve_bounded_type(written, scope)
        if isinstance(type_, types.StructDecl | types.EnumDecl):
            return type_, {}
        if not isinstance(type_, types.StructType | types.EnumType):
            return None, {}
        formals = (f.name for f in type_.declaration.node.formals)
        return type_.declaration, dict(zip(formals, type_.arguments, strict=True))

    def visit_dot_expr(self, node: ast.DotExpr, receiver: types.Type) -> int:
        fields = self.context.fields(receiver)
        index = next((i for i, f in enumerate(fields) if f.name == node.member), None)
        if index is None:
            message = f"{types.describe(receiver)} has no field {node.member!r}"
            raise TypeCheckError(node.loc, "missing-field", message)
        return index

    def visit_index_expr(
        self, node: ast.IndexExpr, receiver: types.Type, index: types.Type
    ) -> types.Type:
        expect_type(types.USIZE, index, node.index.loc)
        if not isinstance(receiver, types.ArrayType | types.SpanType):
            raise TypeCheckError(
                node.loc, "not-an-array", f"{types.describe(receiver)} is not an array"
            )
        return receiver.element

    #
    # Closures
    #

    def lambda_parameters(
        self, node: ast.LambdaExpr, hint: types.FnType | None, scope: Scope
    ) -> tuple[types.Type, ...]:
        require_unique_names(tuple((p.name, p.loc) for p in node.params), "parameter")
        return tuple(
            self.lambda_parameter_type(p, index, hint, scope)
            for index, p in enumerate(node.params)
        )

    def lambda_parameter_type(
        self,
        param: ast.LambdaParam,
        index: int,
        hint: types.FnType | None,
        scope: Scope,
    ) -> types.Type:
        if param.type is not None:
            return self.context.resolve_bounded_type(param.type, scope)
        if hint is None:
            message = f"annotate {param.name}: nothing here says its type"
            raise TypeCheckError(param.loc, "missing-annotation", message)
        return hint.params[index]

    def visit_lambda_expr(
        self, node: ast.LambdaExpr, parameters: tuple[types.Type, ...], body: types.Type
    ) -> types.FnType:
        return types.FnType(parameters, body)

    def called_closure_type(
        self,
        node: ast.CallExpr,
        callee: types.Type,
    ) -> types.FnType:
        if not isinstance(callee, types.FnType):
            raise TypeCheckError(
                node.loc, "not-a-closure", f"{types.describe(callee)} is not a closure"
            )
        if len(node.arguments) != len(callee.params):
            message = f"this closure takes {len(callee.params)} arguments"
            raise TypeCheckError(node.loc, "argument-count", message)
        return callee

    def visit_call_expr(
        self,
        node: ast.CallExpr,
        callee: types.FnType,
        arguments: tuple[types.Type, ...],
    ) -> types.Type:
        for written, parameter, found in zip(
            node.arguments, callee.params, arguments, strict=True
        ):
            expect_type(parameter, found, written.loc)
        return callee.result

    #
    # Method calls
    #

    def method_receiver_type(
        self, node: ast.MethodCallExpr, receiver: types.Type
    ) -> types.Type:
        """A method of the box itself, or else of what it holds."""
        while (
            isinstance(receiver, types.BoxType)
            and self.find_method(receiver, node.method, node.loc) is None
        ):
            receiver = receiver.element
        return receiver

    def trait_call(
        self, node: ast.MethodCallExpr, trait: types.TraitDecl
    ) -> ast.MethodCallExpr:
        """`Trait.method(value, ...)` names the method `value.method(...)`
        cannot when two of the value's traits have one."""
        if not node.arguments:
            raise TypeCheckError(
                node.loc,
                "receiver-mismatch",
                f"write {trait.name}.{node.method}(value, ...) to call the"
                " trait's method on a value",
            )
        return ast.MethodCallExpr(
            loc=node.loc,
            receiver=node.arguments[0],
            method=node.method,
            arguments=node.arguments[1:],
        )

    def find_method(
        self,
        owner: types.Type,
        name: str,
        loc: Loc,
        trait: types.TraitDecl | None = None,
    ) -> Method | Builtin | Cast | None:
        return self.context.lookup_method(owner, name, loc, self.module, trait)

    def resolve_callee(
        self,
        owner: types.Type,
        node: MethodCall,
        has_receiver: bool,
        scope: Scope,
        trait: types.TraitDecl | None,
    ) -> Method | Builtin:
        found = self.find_method(owner, node.method, node.loc, trait)
        if found is None:
            message = f"{types.describe(owner)} has no method {node.method!r}"
            raise TypeCheckError(node.loc, "missing-method", message)
        if not isinstance(found, Method):
            return self.resolve_builtin_call(found, node, has_receiver, scope)
        if found.node.has_self != has_receiver:
            message = (
                "instance method requires a value receiver"
                if found.node.has_self
                else "static method requires a type receiver"
            )
            raise TypeCheckError(node.loc, "receiver-mismatch", message)
        return found

    def resolve_builtin_call(
        self, found: Builtin | Cast, node: MethodCall, has_receiver: bool, scope: Scope
    ) -> Builtin:
        if isinstance(found, Cast):
            return self.cast_to(found, node, has_receiver, scope)
        if has_receiver == found.static or len(node.arguments) != len(found.params):
            on = "its type" if found.static else "a receiver"
            message = f"{node.method} takes {on} and {len(found.params)} arguments"
            raise TypeCheckError(node.loc, "argument-count", message)
        return found

    def cast_to(
        self, found: Cast, node: MethodCall, has_receiver: bool, scope: Scope
    ) -> Builtin:
        """`value.cast(u64)`: its one argument is the type it is cast to."""
        if not has_receiver or len(node.arguments) != 1:
            as_in = f"value.{node.method}(u64)"
            message = f"{node.method} takes the type to cast to, as in {as_in}"
            raise TypeCheckError(node.loc, "argument-count", message)
        target = self.context.resolve_bounded_type(node.arguments[0], scope)
        return self.context.cast(found.receiver, target, node.loc)

    def visit_builtin_call(
        self,
        written: tuple[ast.Expr, ...],
        method: Builtin,
        arguments: tuple[types.Type, ...],
    ) -> types.Type:
        for node, parameter, found in zip(
            written, method.params, arguments, strict=True
        ):
            expect_type(parameter, found, node.loc)
        return method.result

    def method_signature(
        self,
        method: Method,
        node: MethodCall,
        expected: types.Type | None,
        scope: Scope,
    ) -> Signature:
        """A method as its caller sees it: a trait's declaration when it has
        one, in the caller's own types."""
        view = self.context.caller_declaration(method)
        if len(node.arguments) != len(view.params):
            wanted = f"{node.method} expects {len(view.params)} arguments"
            message = f"{wanted}, got {len(node.arguments)}"
            raise TypeCheckError(node.loc, "argument-count", message)
        written = {
            **self.context.declaring_module(method, view).visible,
            **dict(method.bindings),
            "Self": method.receiver,
        }
        formals = tuple(f.name for f in view.formals)
        parameters = tuple(p.type for p in view.params)
        bound = self.known_type_arguments(method, node, expected, scope)
        return Signature(formals, written, parameters, view.return_type, bound)

    def known_type_arguments(
        self,
        method: Method,
        node: MethodCall,
        expected: types.Type | None,
        scope: Scope,
    ) -> Mapping[str, types.Type]:
        """A call's type arguments before its arguments are seen: what the
        expected type says of the result."""
        view = self.context.caller_declaration(method)
        if not view.formals or view.return_type is None or expected is None:
            return {}
        formals = frozenset(f.name for f in view.formals)
        return bind_type_parameters(view.return_type, expected, formals, {})

    def require_method_bounds(
        self, method: Method, type_arguments: tuple[types.Type, ...], loc: Loc
    ) -> None:
        view = self.context.caller_declaration(method)
        home = self.context.declaring_module(method, view)
        self.context.require_bounds(view.formals, type_arguments, loc, home)

    def visit_method_call(
        self,
        node: MethodCall,
        method: Method,
        signature: Signature,
        arguments: tuple[types.Type, ...],
    ) -> Call:
        type_arguments = signature.type_arguments(node.loc)
        self.require_method_bounds(method, type_arguments, node.loc)
        signature.expect_argument_types(node.arguments, arguments)
        return Call(method, type_arguments, signature.result_type(node.loc))

    #
    # Patterns
    #

    def visit_unit_pattern(
        self,
        pattern: ast.LiteralPattern,
        subject: types.Type,
    ) -> None:
        expect_type(subject, types.UNIT, pattern.loc)

    def visit_literal_pattern(
        self, pattern: ast.LiteralPattern, subject: types.Type, literal: types.Type
    ) -> Method | str:
        """What tests a value against a literal: an instruction's template, or
        for a text the prelude's `eq`."""
        expect_type(subject, literal, pattern.loc)
        if subject == types.TEXT:
            eq = self.find_method(types.TEXT, "eq", pattern.loc)
            assert isinstance(eq, Method)
            return eq
        found = self.binary_instruction("==", subject)
        assert found is not None
        return found[0]

    def visit_case_pattern(
        self, pattern: ast.CasePattern, subject: types.Type, scope: Scope
    ) -> Parts:
        """`List.Cons { .. }`, or `.Cons { .. }` of whatever enum the value is."""
        written = pattern.type
        named = None if written is None else lookup_type(scope, written, pattern.loc)
        if not isinstance(subject, types.EnumType) or (
            written is not None and subject.declaration is not named
        ):
            spelled = f"{written or ''}.{pattern.case}"
            message = f"a {types.describe(subject)} is never a {spelled}"
            raise TypeCheckError(pattern.loc, "pattern-mismatch", message)
        require_unique_names(tuple((f.name, f.loc) for f in pattern.fields), "field")
        cases = self.context.cases(subject)
        tag = next((i for i, c in enumerate(cases) if c[0] == pattern.case), None)
        if tag is None:
            message = f"{types.describe(subject)} has no case {pattern.case}"
            raise TypeCheckError(pattern.loc, "missing-case", message)
        of = f"{types.describe(subject)}.{pattern.case}"
        return Parts(
            subject, cases[tag][1], chosen_fields(pattern, cases[tag][1], of), tag
        )

    def visit_struct_pattern(
        self, pattern: ast.StructPattern, subject: types.Type, scope: Scope
    ) -> Parts:
        if pattern.type is None:
            if not isinstance(subject, types.RecordType):
                message = f"a {types.describe(subject)} is not a record"
                raise TypeCheckError(pattern.loc, "pattern-mismatch", message)
        elif not isinstance(
            subject, types.StructType
        ) or subject.declaration is not lookup_type(scope, pattern.type, pattern.loc):
            message = f"a {types.describe(subject)} is never a {pattern.type}"
            raise TypeCheckError(pattern.loc, "pattern-mismatch", message)
        fields = self.context.fields(subject)
        return Parts(
            subject, fields, chosen_fields(pattern, fields, types.describe(subject))
        )

    #
    # Impls
    #

    def visit_impl(
        self,
        impl: types.ImplDecl,
        self_type: types.Type,
        scope: Scope,
    ) -> None:
        self.reject_overlap(impl)
        if impl.trait is None:
            return
        self.context.require_impl_holds(impl, self_type)
        for d in impl.node.def_list:
            self.require_trait_signature(impl, impl.trait, d, self_type, scope)

    def require_trait_signature(
        self,
        impl: types.ImplDecl,
        trait: types.TraitDecl,
        d: ast.Def,
        self_type: types.Type,
        impl_scope: Scope,
    ) -> None:
        required = next(m for m in trait.node.body if m.name == d.name)
        visible = {**trait.module.visible, "Self": self_type}
        wanted = self.signature_shape(required, visible, trait.module)
        if wanted == self.signature_shape(
            d, {**impl_scope, "Self": self_type}, impl.module
        ):
            return
        context = self.context
        scope = context.with_rigid_parameters(visible, trait.module, required.formals)
        must = f"{d.name} must take {spell_signature(required, scope)}"
        message = f"{must} to implement {trait.name}"
        raise TypeCheckError(d.loc, "signature-mismatch", message)

    def signature_shape(
        self,
        node: ast.Def,
        enclosing: Scope,
        module: types.Module,
    ) -> tuple[object, ...]:
        """A method's signature, to compare with another's: its own type
        parameters are named by position, so their names do not matter."""
        formals = {
            f.name: self.parameter_by_position(f, index, module)
            for index, f in enumerate(node.formals)
        }
        scope = {**enclosing, **formals}
        parameters = tuple(resolve_type(p.type, scope) for p in node.params)
        result = resolve_result_type(node, scope)
        return node.has_self, tuple(formals.values()), parameters, result

    def parameter_by_position(
        self, formal: ast.Formal, index: int, module: types.Module
    ) -> types.ParamType:
        bounds = self.context.type_parameter(formal, module).bounds
        ordered = tuple(sorted(bounds, key=lambda b: b.qualified))
        return types.ParamType(f"#{index}", ordered)

    def reject_overlap(self, later: types.ImplDecl) -> None:
        """Two impls that give one type the same method are an error when
        every type of one is a type of the other. Impls that share only some
        of their types are found when a call sees both."""
        impls = self.context.impls
        for earlier in impls[: impls.index(later)]:
            if earlier.trait is later.trait and self.impls_overlap(earlier, later):
                self.report_overlap(earlier, later)

    def impls_overlap(self, earlier: types.ImplDecl, later: types.ImplDecl) -> bool:
        names = {d.name for d in earlier.node.def_list}
        shares = any(d.name in names for d in later.node.def_list)
        if later.trait is None and not shares:
            return False
        return (
            self.context.match_impl(earlier, self.context.rigid_impl_type(later))
            is not None
            or self.context.match_impl(later, self.context.rigid_impl_type(earlier))
            is not None
        )

    def report_overlap(self, earlier: types.ImplDecl, later: types.ImplDecl) -> None:
        place = earlier.node.loc.as_link()
        if later.trait is not None:
            raise TypeCheckError(
                later.node.loc,
                "overlapping-impls",
                f"this impl of {later.trait.name} and the one at {place}"
                " are for the same type",
            )
        names = {d.name for d in earlier.node.def_list}
        shared = next(d for d in later.node.def_list if d.name in names)
        raise TypeCheckError(
            shared.loc,
            "duplicate-name",
            f"duplicate method {shared.name!r}: the impl at {place} defines it"
            " for the same type",
        )

    def is_exhaustive(
        self, rows: tuple[tuple[ast.Pattern, ...], ...], columns: tuple[types.Type, ...]
    ) -> bool:
        return not self.is_useful(rows, (WILDCARD,) * len(columns), columns)

    def is_useful(
        self,
        rows: tuple[tuple[ast.Pattern, ...], ...],
        row: tuple[ast.Pattern, ...],
        columns: tuple[types.Type, ...],
    ) -> bool:
        """Whether `row` matches some tuple of values that no row of `rows` does.

        A match covers every value when a row of wildcards is of no use after
        its arms, and an arm can be reached when it is of use after the arms
        before it.

        The first column splits by what its type can be: each case of an enum,
        each bool, the fields of a struct or record. A pattern that matches
        anything stays in every split; a type with no such split, like i32,
        is told apart only by the literals written. A column where neither
        `row` nor any of `rows` tests anything is not split, which is also what
        ends the descent into a recursive enum.
        """
        if not columns:
            return not rows
        first, rest = columns[0], columns[1:]
        head = row[0]
        splits = self.type_splits(first)
        if is_irrefutable(head):
            if not splits or all(is_irrefutable(r[0]) for r in rows):
                kept = tuple(r[1:] for r in rows if is_irrefutable(r[0]))
                return self.is_useful(kept, row[1:], rest)
        elif not splits:
            splits = (Split(literal=head),)
        return any(
            self.is_useful(
                tuple(
                    opened + r[1:]
                    for r in rows
                    if (opened := split.open(r[0])) is not None
                ),
                mine + row[1:],
                split.columns + rest,
            )
            for split in splits
            if (mine := split.open(head)) is not None
        )

    def type_splits(self, type_: types.Type) -> tuple[Split, ...]:
        """The ways a value of the type can be made, when they can be listed."""
        match type_:
            case types.BoxType(element=element):
                # A pattern meets what a box holds, not the box.
                return self.type_splits(element)
            case types.EnumType():
                cases = self.context.cases(type_)
                return tuple(Split(fields, name) for name, fields in cases)
            case types.PrimitiveType(name="bool"):
                return Split(literal=TRUE), Split(literal=FALSE)
            case types.StructType() | types.RecordType():
                return (Split(self.context.fields(type_)),)
            case _:
                return ()


type MethodCall = ast.MethodCallExpr


@dataclass(frozen=True)
class WrittenCase:
    """A case as a program writes it: `List.Cons { .. }`, `List.Nil`, or
    `.Some { .. }` with no enum, which its place says."""

    loc: Loc
    enum: ast.Expr | None
    name: str
    fields: tuple[ast.RecordField, ...]


@dataclass(frozen=True)
class Operation:
    """An instruction and the type of its value; with no template, the
    operand is the value as it is."""

    template: str | None
    type: types.Type


@dataclass(frozen=True)
class Call:
    method: Method
    type_arguments: tuple[types.Type, ...]
    result: types.Type


@dataclass(frozen=True)
class Parts:
    """A struct, a record or one case of an enum taken apart, or put together:
    its fields, and which of them each field written stands for."""

    type: types.Type
    fields: tuple[types.Field, ...]
    chosen: tuple[int, ...]
    tag: int | None = None


@dataclass(frozen=True)
class Signature:
    """What the arguments of a call, or the fields of a construction, are
    held to: the type written for each, and the type arguments known so far.
    Each argument in turn is given what the ones before it taught, so
    `Cons { head = x, tail = Nil }` learns `T` from `x` before `Nil` needs it.

    The types are written where the callee is declared, and `written` is what
    names mean there. `answer` is what comes back: a written type, none for
    unit, or the struct or enum being built.
    """

    formals: tuple[str, ...]
    written: Scope
    parameters: tuple[ast.Expr, ...]
    answer: ast.Expr | types.StructDecl | types.EnumDecl | None
    bound: Mapping[str, types.Type]

    def expected_argument_type(self, index: int) -> types.Type | None:
        parameter = self.parameters[index]
        needed = type_names_mentioned(parameter) & frozenset(self.formals)
        return self.resolve_type(parameter) if needed <= self.bound.keys() else None

    def with_argument_type(self, index: int, actual: types.Type) -> Signature:
        formals = frozenset(self.formals)
        bound = bind_type_parameters(
            self.parameters[index], actual, formals, self.bound
        )
        return replace(self, bound=bound)

    def type_arguments(self, loc: Loc) -> tuple[types.Type, ...]:
        missing = tuple(f for f in self.formals if f not in self.bound)
        if missing:
            message = f"cannot infer {', '.join(missing)}; write the type arguments"
            raise TypeCheckError(loc, "cannot-infer", message)
        return tuple(self.bound[f] for f in self.formals)

    def resolve_type(self, node: ast.Expr) -> types.Type:
        return resolve_type(node, {**self.written, **self.bound})

    def expect_argument_types(
        self, nodes: tuple[ast.Expr, ...], found: tuple[types.Type, ...]
    ) -> None:
        for node, parameter, type_ in zip(nodes, self.parameters, found, strict=True):
            expect_type(self.resolve_type(parameter), type_, node.loc)

    def result_type(self, loc: Loc) -> types.Type:
        arguments = self.type_arguments(loc)
        match self.answer:
            case types.StructDecl():
                return types.StructType(self.answer, arguments)
            case types.EnumDecl():
                return types.EnumType(self.answer, arguments)
            case None:
                return types.UNIT
            case _:
                return self.resolve_type(self.answer)


def expect_type(expected: types.Type, found: types.Type, loc: Loc) -> None:
    if found != expected:
        message = f"expected {types.describe(expected)}, found {types.describe(found)}"
        raise TypeCheckError(loc, "type-mismatch", message)


def spell_signature(node: ast.Def, scope: Scope) -> str:
    parameters = ", ".join(
        types.describe(resolve_type(p.type, scope)) for p in node.params
    )
    return f"({parameters}) -> {types.describe(resolve_result_type(node, scope))}"


def boxed_hint(expected: types.Type | None) -> types.Type | None:
    return expected.element if isinstance(expected, types.BoxType) else None


def element_hint(expected: types.Type | None) -> types.Type | None:
    return expected.element if isinstance(expected, types.ArrayType) else None


def record_hints(
    node: ast.RecordExpr,
    expected: types.Type | None,
) -> Mapping[str, types.Type]:
    """The type each field is expected to have, when the record expected has
    exactly the fields written."""
    if not isinstance(expected, types.RecordType):
        return {}
    hints = {f.name: f.type for f in expected.fields}
    return hints if set(hints) == {f.name for f in node.fields} else {}


def lambda_hint(
    node: ast.LambdaExpr,
    expected: types.Type | None,
) -> types.FnType | None:
    if isinstance(expected, types.FnType) and len(expected.params) == len(node.params):
        return expected
    return None


def literal_first(node: ast.BinaryExpr) -> bool:
    """`0 == n`: a literal has no effects, so its type can come second."""
    return is_literal(node.left) and not is_literal(node.right)


#
# Operators and construction
#


OPERATOR_METHODS: Mapping[str, str] = {"==": "eq", "!=": "ne"}


def integer_type(expected: types.Type | None) -> types.PrimitiveType:
    if isinstance(expected, types.PrimitiveType) and expected.name in builtins.INTEGERS:
        return expected
    return types.INT32


def undefined_operator_error(
    operator: str,
    type_: types.Type,
    loc: Loc,
) -> TypeCheckError:
    return TypeCheckError(
        loc,
        "undefined-operator",
        f"operator {operator} is not defined for {types.describe(type_)}",
    )


def fields_differ(
    written: tuple[ast.RecordField, ...], declared: tuple[ast.Param, ...]
) -> bool:
    return {f.name for f in written} != {p.name for p in declared}


def constructor_signature(
    declaration: types.StructDecl | types.EnumDecl,
    declared: tuple[ast.Param, ...],
    written: tuple[ast.RecordField, ...],
    bound: Mapping[str, types.Type],
) -> Signature:
    require_unique_names(tuple((f.name, f.loc) for f in written), "field")
    declared_types = {p.name: p.type for p in declared}
    formals = tuple(f.name for f in declaration.node.formals)
    parameters = tuple(declared_types[f.name] for f in written)
    return Signature(
        formals, declaration.module.visible, parameters, declaration, bound
    )


def named_without_arguments(
    found: types.Type | types.Declaration, expected: types.Type | None
) -> types.Type | types.StructDecl | types.EnumDecl | None:
    """A generic struct or enum named without its arguments: the expected
    type when it is one of it, and else the declaration, whose arguments are
    read off the fields. None for any other name."""
    if (
        not isinstance(found, types.StructDecl | types.EnumDecl)
        or not found.node.formals
    ):
        return None
    if isinstance(expected, types.StructType | types.EnumType):
        return expected if expected.declaration is found else found
    return found


def chosen_fields(
    pattern: ast.StructPattern | ast.CasePattern,
    fields: tuple[types.Field, ...],
    of: str,
) -> tuple[int, ...]:
    names = [f.name for f in fields]
    for f in pattern.fields:
        if f.name not in names:
            raise TypeCheckError(
                f.loc, "missing-field", f"{of} has no field {f.name!r}"
            )
    return tuple(names.index(f.name) for f in pattern.fields)


#
# Patterns
#


@dataclass(frozen=True)
class Split:
    """One way to make a value: one case of an enum, the one way a struct or
    a record is made, or being what a literal is."""

    fields: tuple[types.Field, ...] = ()
    case: str | None = None
    literal: ast.Pattern | None = None

    @property
    def columns(self) -> tuple[types.Type, ...]:
        return tuple(f.type for f in self.fields)

    def open(self, pattern: ast.Pattern) -> tuple[ast.Pattern, ...] | None:
        """A pattern's own patterns for the parts of a value made this way,
        or None when the pattern does not match such a value."""
        if is_irrefutable(pattern):
            return (WILDCARD,) * len(self.fields)
        if self.literal is not None:
            return () if matches_literal(pattern, self.literal) else None
        if isinstance(pattern, ast.CasePattern) and pattern.case != self.case:
            return None
        if isinstance(pattern, ast.CasePattern | ast.StructPattern):
            return tuple(field_pattern(pattern, f.name) for f in self.fields)
        return None


def matches_literal(pattern: ast.Pattern, literal: ast.Pattern) -> bool:
    return is_irrefutable(pattern) or (
        isinstance(pattern, ast.LiteralPattern)
        and isinstance(literal, ast.LiteralPattern)
        and literal_key(pattern.value) == literal_key(literal.value)
    )


def literal_key(node: ast.Expr) -> tuple[type, object]:
    match node:
        case (
            ast.IntExpr(value=value)
            | ast.FloatExpr(value=value)
            | ast.StringExpr(value=value)
            | ast.BoolExpr(value=value)
        ):
            return type(node), value
        case _:
            return type(node), None


def is_irrefutable(pattern: ast.Pattern) -> bool:
    return isinstance(pattern, ast.WildcardPattern | ast.BindPattern) or (
        isinstance(pattern, ast.LiteralPattern)
        and isinstance(pattern.value, ast.ParenExpr)
    )


def field_pattern(
    pattern: ast.StructPattern | ast.CasePattern, name: str
) -> ast.Pattern:
    for f in pattern.fields:
        if f.name == name:
            return written_pattern(f)
    return ast.WildcardPattern(loc=pattern.loc)


def written_pattern(f: ast.FieldPattern) -> ast.Pattern:
    """`{ x }` binds the field `x` to the name `x`."""
    return f.pattern or ast.BindPattern(loc=f.loc, name=f.name)


# Where a pattern the checker makes up stands: it is never reported.
ANYWHERE = Loc(
    feedback.Module(Path("<checker>"), ""),
    feedback.Span(feedback.Cursor(0, 0), feedback.Cursor(0, 0)),
)


WILDCARD = ast.WildcardPattern(loc=ANYWHERE)
TRUE = ast.LiteralPattern(loc=ANYWHERE, value=ast.BoolExpr(loc=ANYWHERE, value=True))
FALSE = ast.LiteralPattern(loc=ANYWHERE, value=ast.BoolExpr(loc=ANYWHERE, value=False))


#
# Literals
#


def is_literal(node: ast.Expr) -> bool:
    return literal_value(node) is not None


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


def literal_value(node: ast.Expr) -> int | float | None:
    """The value of a number literal. A sign written on a literal is part of
    it, so `-128` is an i8 and `-1` takes the type its place expects."""
    match node:
        case ast.IntExpr(value=value) | ast.FloatExpr(value=value):
            return value
        case ast.UnaryExpr(
            operator="+" | "-" as sign,
            operand=ast.IntExpr(value=value) | ast.FloatExpr(value=value),
        ):
            return -value if sign == "-" else value
        case _:
            return None
