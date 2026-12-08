/**
 * @file Snail grammar for tree-sitter
 * @author Nikhil Idiculla <nikhil.idiculla@gmail.com>
 * @license MIT
 */

/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

export default grammar({
    name: "snail",

    // A comment is an extra, so it never decides a parse; the AST builder
    // gives each to the line it is written above.
    extras: $ => [/\s/, $.comment],

    word: $ => $.identifier,

    // A def's `params` is the self or the plain list itself.
    inline: $ => [$.param_list],

    // None: the parse table is deterministic, and nothing declares a
    // precedence. The shape of the rules settles every choice.
    conflicts: _ => [],

    // Formers delimit definitions and expressions even without newlines.
    reserved: {
        global: _ => [
            "struct", "enum", "trait", "impl", "for", "def", "let", "self",
            "export", "import", "fmt", "match", "and", "or",
            "if", "else", "true", "false", "extern", "from", "Fn",
        ],
    },

    rules: {
        // A module: what it exports, what it imports, then its definitions.
        // A module that exports or imports nothing leaves that clause out;
        // when both are written, the export comes first.
        module: $ => seq(
            optional(field("export", $.export)),
            optional(field("import", $.import)),
            repeat(field("definition", choice($.def, $.extern_def, $.impl))),
        ),

        //
        // Modules
        //

        // Each file is a module. `export { Point }` exports Point's bundle:
        // the declaration and its impls. A def is exported by its name.
        export: $ => seq("export", "{", comma(field("name", $.identifier)), "}"),

        // `import { geo.points { Point } }` reads geo/points.snail.
        import: $ => seq("import", "{", repeat(field("group", $.import_group)), "}"),
        import_group: $ => seq(
            field("module", $.module_path),
            "{",
            comma(field("name", $.identifier)),
            "}",
        ),
        module_path: $ => sep1($.identifier, "."),

        //
        // Definitions
        //

        // `for[T: Display, n: usize]`: the parameters a call or an impl's
        // receiver says, written before the def or impl they belong to.
        binders: $ => seq("for", "[", comma1(field("binder", $.binder)), "]"),

        // `T: Eq + Display`: each bound is a trait T implements. `n: usize`
        // is a number the program is compiled for, as a type parameter is a
        // type.
        binder: $ => seq(
            field("name", $.identifier),
            ":",
            sep1(field("bound", $._type), "+"),
        ),

        // `def f(n: i64): i64 = e;`, `def Box(T: Type) := struct { .. };`
        // with the type left out, `def tau: f64 = e;` with no parameters, and
        // in a trait `def eq(self, other: Self): bool;` with no body. Every
        // def ends at its `;`.
        def: $ => seq(
            optional(field("binders", $.binders)),
            "def",
            field("name", $.identifier),
            optional(field("params", $.param_list)),
            choice(
                seq(":", field("type", $._type), optional(seq("=", field("body", $._expr)))),
                seq(":=", field("body", $._expr)),
            ),
            ";",
        ),

        // A function the host supplies, imported under its link name. It
        // takes no type parameters, and answers unit when it states nothing.
        extern_def: $ => seq(
            "extern",
            "def",
            field("name", $.identifier),
            field("params", $.param_list),
            optional(seq(":", field("type", $._type))),
            "from",
            field("link_name", $.string_literal),
            ";",
        ),

        // `impl T { .. }` gives T methods of its own; `impl T: Trait { .. }`
        // implements a trait for it. A method is defined here or, as an
        // `extern def`, imported from the host.
        impl: $ => seq(
            optional(field("binders", $.binders)),
            "impl",
            field("type", $._head),
            optional(seq(":", field("trait", $._head))),
            "{",
            repeat(field("member", choice($.def, $.extern_def))),
            "}",
        ),

        //
        // Expressions, loosest first
        //
        // As in the yacc grammar for C (doc/c-grammar/c.y), precedence is the
        // shape of the rules: a ladder of tiers, each an expression of the
        // tier just tighter or one of its own forms. `tier` writes a binary
        // tier. A type is an expression, written where its tier allows. A
        // closure runs as far right as it can, so it is no operand of an
        // operator.
        //

        _type: $ => $._unary_expr,

        _expr: $ => choice($._or_expr, $.lambda_expr),

        // `&` and `^` bind tighter than a comparison, so `x & 1 == 0` tests
        // a bit.
        ...tier("or", "or", "and"),
        ...tier("and", "and", "equality"),
        ...tier("equality", choice("==", "!="), "relational"),
        ...tier("relational", choice("<", "<=", ">", ">="), "bit_or"),
        ...tier("bit_or", "|", "bit_xor"),
        ...tier("bit_xor", "^", "bit_and"),
        ...tier("bit_and", "&", "shift"),
        ...tier("shift", choice("<<", ">>"), "additive"),
        ...tier("additive", choice("+", "-"), "multiplicative"),
        ...tier("multiplicative", choice("*", "/", "%"), "unary"),

        // `&e` puts the value of `e` in a new box, and `&T` is the type of
        // such a box.
        _unary_expr: $ => choice($._closed_expr, $.unary_expr, $.fn_type),
        unary_expr: $ => seq(
            field("operator", choice("+", "-", "!", "~", "&")),
            field("operand", $._unary_expr),
        ),

        // `|x: i32| x + 1`, or `|| e` taking nothing. A closure copies what
        // it mentions; it cannot name itself, so it is never recursive.
        lambda_expr: $ => seq(
            choice("||", seq("|", comma(field("param", $.lambda_param)), "|")),
            field("body", $._expr),
        ),
        lambda_param: $ => seq(
            field("name", $.identifier),
            optional(seq(":", field("type", $._type))),
        ),

        // What a postfix operator applies to.
        _closed_expr: $ => choice(
            $.int_expr,
            $.float_expr,
            $.string_expr,
            $.bool_expr,
            $.record_expr,
            $.record_type,
            $.array_expr,
            $.name_expr,
            $.paren_expr,
            $.block,
            $.if_expr,
            $.match_expr,
            $.fmt_expr,
            $.struct_expr,
            $.enum_expr,
            $.trait_expr,
            $.construction_expr,
            $.expected_case_expr,
            $.call_expr,
            $.index_expr,
            $.method_call_expr,
            $.dot_expr,
            $.deref_expr,
        ),

        // `{ let a = f(); a + 1 }`: statements, then the value, which is
        // unit when there is none. Every statement ends at its `;`, one
        // that ends in a brace too.
        block: $ => seq(
            "{",
            repeat(field("statement", choice($.let_statement, $.expr_statement))),
            optional(field("value", $._expr)),
            "}",
        ),

        // `let Point { x, y } = p;`: a let binds by a pattern that matches
        // every value of its type.
        let_statement: $ => seq(
            "let",
            field("pattern", $.pattern),
            optional(seq(":", field("type", $._type))),
            "=",
            field("init", $._expr),
            ";",
        ),

        // A value is dropped only when it is unit; `let _ = e;` drops any.
        expr_statement: $ => seq(field("expr", $._expr), ";"),

        // Without `else`, the block is unit.
        if_expr: $ => seq(
            "if",
            "(",
            field("condition", $._expr),
            ")",
            field("consequence", $.block),
            optional(seq("else", field("alternative", choice($.block, $.if_expr)))),
        ),

        match_expr: $ => seq(
            "match",
            "(",
            field("value", $._expr),
            ")",
            "{",
            comma(field("arm", $.match_arm)),
            "}",
        ),
        match_arm: $ => seq(
            field("pattern", $.pattern),
            "=>",
            field("body", $._expr),
        ),

        // A bare name binds. A case is written with a dot, `List.Cons`, or
        // `.Cons` for the enum the value is; a struct with its braces.
        pattern: $ => choice(
            $.hole,
            $.identifier,
            $.literal_pattern,
            $.case_pattern,
            $.struct_pattern,
            $.record_pattern,
        ),

        literal_pattern: $ => choice(
            seq(optional(field("negative", "-")), field("value", choice($.int_literal, $.float_literal))),
            field("value", choice($.string_literal, "true", "false")),
            seq("(", ")"),
        ),

        // `Color.Rgb { r, g = 0 }` tests the case and the fields it names; a
        // case alone, `Color.Rgb`, matches whatever its fields hold.
        case_pattern: $ => seq(
            optional(field("type", $.identifier)),
            ".",
            field("case", $.identifier),
            optional(seq("{", comma1(field("field", $.field_pattern)), "}")),
        ),

        // `Point { x, y = 0 }`: `x` alone binds the field to its own name.
        struct_pattern: $ => seq(
            field("type", $.identifier),
            "{",
            comma(field("field", $.field_pattern)),
            "}",
        ),

        // `{ a, b = 0 }` matches a record's fields.
        record_pattern: $ => seq("{", comma(field("field", $.field_pattern)), "}"),

        field_pattern: $ => seq(
            field("name", $.identifier),
            optional(seq("=", field("pattern", $.pattern))),
        ),

        // `struct { x: f32, y: f32 }` is a new type each time it is
        // written: a def names it, `def Vec2 := struct { .. };`.
        struct_expr: $ => seq("struct", "{", comma(field("field", $.param)), "}"),

        // `enum { Red, Rgb { r: u8, g: u8, b: u8 } }`: a case holds its
        // values as named fields, like a struct, and one with none has no
        // braces.
        enum_expr: $ => seq("enum", "{", comma1(field("case", $.enum_case)), "}"),
        enum_case: $ => seq(
            field("name", $.identifier),
            optional(seq("{", comma1(field("field", $.param)), "}")),
        ),

        // `trait: PartialEq { .. }`: a type that implements it implements
        // PartialEq too, and a bound of it gives PartialEq's methods. A
        // method without a body is required of each impl; one with a body
        // serves every impl, which cannot replace it.
        trait_expr: $ => seq(
            "trait",
            optional(seq(":", sep1(field("super", $._head), "+"))),
            "{",
            repeat(field("member", $.def)),
            "}",
        ),

        bool_expr: _ => field("value", choice("true", "false")),

        array_expr: $ => seq("[", comma(field("element", $._expr)), "]"),

        record_expr: $ => seq("{", comma1(field("field", $.record_field)), "}"),
        record_field: $ => seq(
            field("name", $.identifier),
            "=",
            field("value", $._expr),
        ),

        record_type: $ => seq("{", comma1(field("field", $.param)), "}"),

        int_expr: $ => field("value", $.int_literal),
        float_expr: $ => field("value", $.float_literal),
        string_expr: $ => field("value", $.string_literal),
        name_expr: $ => field("name", choice($.identifier, "self")),

        // An empty pair of parentheses is the unit value.
        paren_expr: $ => seq("(", optional(field("value", $._expr)), ")"),

        // `fmt("first {}, total {}\n", first, total)`: the format's text with
        // each value in place of its `{}`. The format is a literal, so its
        // holes are counted when the program is compiled. `fmt` is reserved,
        // so this is never the call of a function.
        fmt_expr: $ => seq(
            "fmt",
            "(",
            field("format", $.string_literal),
            repeat(seq(",", field("argument", $._expr))),
            optional(field("trailing_comma", ",")),
            ")",
        ),

        // Calling a function or a closure, `f(x)`, converting, `i64(x)`, or
        // a type with its arguments, `Span(i32)`: what the callee names says
        // which. `x.f(y)` is a method, so a closure held in a field is
        // called as `(x.f)(y)`.
        call_expr: $ => seq(
            field("callee", $._callee),
            field("arguments", $.argument_list),
        ),

        _callee: $ => choice(
            $.name_expr,
            $.paren_expr,
            $.call_expr,
            $.index_expr,
            $.method_call_expr,
        ),

        // `.Some { value = 4 }`: a case of the enum the place expects.
        expected_case_expr: $ => seq(
            ".",
            field("case", $.identifier),
            optional(seq("{", comma1(field("field", $.record_field)), "}")),
        ),

        // `Box(i32) { value = 42 }`, or a case with its fields,
        // `Color.Rgb { r = 1, g = 2, b = 3 }`.
        construction_expr: $ => seq(
            field("type", choice($.name_expr, $.call_expr, $.dot_expr)),
            "{",
            comma(field("field", $.record_field)),
            "}",
        ),

        index_expr: $ => seq(
            field("receiver", $._closed_expr),
            "[",
            field("index", $._expr),
            "]",
        ),

        // A method of a value, `p.area()`; of a type, `Point.origin()`; or a
        // trait's method on a value, `Display.display(p)`: the receiver says
        // which.
        method_call_expr: $ => seq(
            field("receiver", $._closed_expr),
            ".",
            field("method", $.identifier),
            field("arguments", $.argument_list),
        ),

        // A field of a value, or a case of an enum: the receiver says which.
        dot_expr: $ => seq(
            field("receiver", $._closed_expr),
            ".",
            field("member", $.identifier),
        ),

        // `p.*` copies the value out of a box. A field, a method or an index
        // reaches through a box without it.
        deref_expr: $ => seq(field("receiver", $._closed_expr), ".", "*"),

        // A closure's type: `Fn(i32, i32) -> bool`.
        fn_type: $ => seq(
            "Fn",
            "(",
            comma(field("param", $._expr)),
            ")",
            "->",
            field("result", $._unary_expr),
        ),

        // A type where an open brace follows: an impl's type and trait, a
        // trait's supertraits. `Box(T) {` there opens the body, so nothing
        // in this class is built with braces after a name.
        _head: $ => choice($._head_closed, alias($._head_box, $.unary_expr)),
        _head_box: $ => seq(field("operator", "&"), field("operand", $._head)),
        _head_closed: $ => choice(
            $.name_expr,
            $.paren_expr,
            $.record_type,
            alias($._head_call, $.call_expr),
            alias($._head_dot, $.dot_expr),
        ),
        _head_call: $ => seq(
            field("callee", choice(
                $.name_expr,
                alias($._head_call, $.call_expr),
                alias($._head_dot, $.dot_expr),
            )),
            field("arguments", $.argument_list),
        ),
        _head_dot: $ => seq(
            field("receiver", $._head_closed),
            ".",
            field("member", $.identifier),
        ),

        //
        // Terminals
        //

        // Identifiers start with a letter or underscore, as in the skeleton.
        // Underscores alone are a hole.
        identifier: _ => /(_[0-9_]*)?[A-Za-z][a-zA-Z0-9_]*/,
        hole: _ => /_[0-9_]*/,

        int_literal: _ => /[0-9]+/,
        float_literal: _ => token(choice(
            /[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?/,
            /[0-9]+[eE][+-]?[0-9]+/,
        )),

        string_literal: _ => token(seq(
            '"',
            repeat(choice(/[^"\\\r\n]/, /\\[^\r\n]/)),
            '"',
        )),

        // A block of `#` lines, one right after another: a blank line or a
        // line of code ends it.
        comment: _ => token(seq(
            "#",
            /[^\r\n]*/,
            repeat(seq(/\r?\n[ \t]*#/, /[^\r\n]*/)),
        )),

        //
        // Helpers
        //

        param_list: $ => choice($.self_param_list, $.plain_param_list),
        self_param_list: $ => seq("(", field("self", "self"), optional(choice(
            field("trailing_comma", ","),
            seq(",", comma1($.param)),
        )), ")"),
        plain_param_list: $ => seq("(", comma($.param), ")"),
        param: $ => seq(
            field("name", $.identifier),
            ":",
            field("type", $._type),
        ),

        argument_list: $ => seq("(", comma(field("argument", $._expr)), ")"),
    },
});

/** @param {RuleOrLiteral} rule */
function comma(rule) {
    return optional(comma1(rule));
}

/**
 * A binary tier of the expression ladder, as LALRPOP would write the macro
 * `Tier<Op, Tighter>`: `_<name>_expr` is an expression of the tier `tighter`
 * or the operation `_<name>_operation`, shown as a `binary_expr`. The
 * operation's left operand is the tier itself, so it is left-associative.
 *
 * @param {string} name
 * @param {RuleOrLiteral} operator
 * @param {string} tighter
 */
function tier(name, operator, tighter) {
    return {
        [`_${name}_expr`]: (/** @type {any} */ $) => choice(
            $[`_${tighter}_expr`],
            alias($[`_${name}_operation`], $.binary_expr),
        ),
        [`_${name}_operation`]: (/** @type {any} */ $) => seq(
            field("left", $[`_${name}_expr`]),
            field("operator", operator),
            field("right", $[`_${tighter}_expr`]),
        ),
    };
}

/**
 * @param {RuleOrLiteral} rule
 * @param {string} separator
 */
function sep1(rule, separator) {
    return seq(rule, repeat(seq(separator, rule)));
}

/** @param {RuleOrLiteral} rule */
function comma1(rule) {
    return seq(
        rule,
        repeat(seq(",", rule)),
        optional(field("trailing_comma", ",")),
    );
}
