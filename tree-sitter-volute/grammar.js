/**
 * @file Volute grammar for tree-sitter
 * @author Nikhil Idiculla <nikhil.idiculla@gmail.com>
 * @license MIT
 */

/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

export default grammar({
    name: "volute",

    // Comments are extras, so they never decide a parse; the AST builder
    // attaches each contiguous run of them to the definition that follows.
    extras: $ => [/\s/, $.comment],

    word: $ => $.lid,

    // A def's `params` is the self or the plain list itself.
    inline: $ => [$.param_list],

    // Formers delimit definitions and expressions even without newlines.
    reserved: {
        global: _ => [
            "struct", "enum", "self", "trait", "impl", "for", "def", "noa", "let", "in",
            "export", "import", "derive", "cfg", "fmt", "include_str",
            "match", "with", "and", "or",
            "if", "then", "else", "true", "false", "extern", "intrinsic", "from",
        ],
    },

    supertypes: $ => [
        $.type,
    ],

    rules: {
        // A file is one module: what it exports, what it imports, then its
        // definitions. A file that exports or imports nothing leaves that
        // clause out; when both are written, the export comes first.
        file: $ => seq(
            optional(field("export", $.export)),
            optional(field("import", $.import)),
            repeat(field("definition", choice($.struct, $.enum, $.trait, $.impl))),
        ),

        //
        // Modules
        //

        // Each file is a module. `export { Point }` exports Point's bundle:
        // the declaration and its impls.
        export: $ => seq("export", "{", comma(field("name", $.tid)), "}"),

        // `import { geo.points { Point } }` reads geo/points.volute.
        import: $ => seq("import", "{", repeat(field("group", $.import_group)), "}"),
        import_group: $ => seq(
            optional(field("cfg", $.cfg_list)),
            field("module", $.module_path),
            "{",
            comma(field("name", $.tid)),
            "}",
        ),
        module_path: $ => sep1($.lid, "."),

        //
        // Definitions
        //

        // `derive(PartialEq, Eq)` asks for the impls a trait can write
        // itself, from the fields or cases. `derive` is reserved, so it can
        // never continue an expression.
        derive_attribute: $ => seq(
            "derive",
            "(",
            comma(field("trait", $.tid)),
            ")",
        ),

        // `cfg(os = linux, arch = x86_64)` selects a definition for matching builds.
        cfg_list: $ => repeat1($.cfg_attribute),

        cfg_attribute: $ => seq(
            "cfg",
            "(",
            comma1(field("predicate", $.cfg_predicate)),
            ")",
        ),

        cfg_predicate: $ => seq(
            field("key", $.lid),
            "=",
            field("value", $.lid),
        ),

        // Prefix attributes on a data definition: `cfg(...)` before `derive(...)`.
        _attributes_prefix: $ => choice(
            seq(
                field("cfg", $.cfg_list),
                repeat(field("derive", $.derive_attribute)),
            ),
            repeat1(field("derive", $.derive_attribute)),
        ),

        // A struct is its fields, in braces like a record type:
        // `struct Vec2 { x: Float32, y: Float32 }`, optionally followed by
        // its inherent methods. One with no fields has no braces: `struct Marker`.
        // An opaque host handle has no fields or type parameters:
        // `struct extern GpuBuffer`.
        struct: $ => seq(
            optional($._attributes_prefix),
            "struct",
            choice(
                seq(field("extern", "extern"), field("name", $.tid)),
                seq(
                    field("name", $.tid),
                    optional(field("formals", $.formal_list)),
                    optional(seq("{", comma1(field("field", $.field_decl)), "}")),
                ),
            ),
            repeat(field("def_list", choice($.def, $.extern_def, $.intrinsic_def))),
        ),

        // `enum Color | Red | Green | Rgb { r: UInt8, g: UInt8, b: UInt8 }`,
        // optionally followed by its inherent methods.
        enum: $ => seq(
            optional($._attributes_prefix),
            "enum",
            field("name", $.tid),
            optional(field("formals", $.formal_list)),
            repeat1(seq("|", field("case", $.enum_case))),
            repeat(field("def_list", choice($.def, $.extern_def, $.intrinsic_def))),
        ),

        // A case holds its values as named fields, like a struct, and one
        // with none has no braces.
        enum_case: $ => seq(
            field("name", $.tid),
            optional(seq("{", comma1(field("field", $.field_decl)), "}")),
        ),

        // `trait Eq: PartialEq =`: a type that implements Eq implements
        // PartialEq too, and a bound of Eq gives PartialEq's methods.
        // A method without a body is required of each impl; one with a body
        // serves every impl, which cannot replace it. A trait with no
        // methods has no `=` either: `trait Any`.
        trait: $ => seq(
            optional(field("cfg", $.cfg_list)),
            "trait",
            field("name", $.tid),
            optional(field("formals", $.formal_list)),
            optional(seq(":", sep1(field("super", $.type), "+"))),
            optional(seq("=", repeat1(field("body", choice($.def, $.abstract_def))))),
        ),

        // `impl T =` gives T methods of its own; `impl T: Trait =` implements
        // a trait for it. Type parameters come first: `for<T: Show> impl ...`.
        // An impl with no methods has no `=` either: `impl Int8: Eq`. A method
        // is defined here, imported from the host as an `extern def`, or bound
        // to a compiler intrinsic as an `intrinsic def`.
        impl: $ => seq(
            optional(field("cfg", $.cfg_list)),
            optional(seq("for", field("formals", $.formal_list))),
            "impl",
            field("type", $.type),
            optional(seq(":", field("trait", $.type))),
            optional(seq("=", field("def_list", repeat1(choice($.def, $.extern_def, $.intrinsic_def))))),
        ),

        field_decl: $ => seq(
            field("declaration", $.param),
        ),

        // A def, abstract def, extern def and intrinsic def share their signature.
        // An omitted return type is Unit. `noa` forbids allocation inside the body.
        _signature: $ => seq(
            "def",
            field("name", $.lid),
            optional(field("formals", $.formal_list)),
            field("params", $.param_list),
            optional(field("noa", "noa")),
            optional(seq("->", field("return_type", $.type))),
        ),

        def: $ => seq(
            $._signature,
            "=",
            field("body", $._expr),
        ),

        // Required of each impl of the trait that declares it.
        abstract_def: $ => $._signature,

        // A method the host supplies, imported under its link name. It takes
        // no type parameters.
        extern_def: $ => seq(
            "extern",
            $._signature,
            "from",
            field("link_name", $.string_literal),
        ),

        // A compiler-supplied intrinsic, bound by its intrinsic name (stdlib only).
        intrinsic_def: $ => seq(
            "intrinsic",
            $._signature,
            "from",
            field("link_name", $.string_literal),
        ),

        //
        // Expressions, loosest first
        //
        // As in the yacc grammar for C (doc/c-grammar/c.y), precedence is the
        // shape of the rules: a ladder of tiers, each an expression of the
        // tier just tighter or one of its own forms. `tier` writes a binary
        // tier. `let`, `if`, and `match` run as far right as they can, so
        // none is an operand of an operator: an expression may end in one,
        // after a `;` if anything comes first.
        //

        _expr: $ => choice(
            $._sequence_expr,
            alias($._sequence_then_open, $.sequence_expr),
            $._open_expr,
        ),

        _sequence_then_open: $ => binary($._sequence_expr, ";", $._open_expr),

        _open_expr: $ => choice($.let_expr, $.if_expr, $.match_expr),

        // `;` chains an effectful expression with the next; `&`, `^`, and `|`
        // bind tighter than comparisons, so `x & 1 == 0` and `a | b == c`
        // group the bitwise operation first.
        ...tier("sequence", ";", "or", "sequence_expr"),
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

        // A unary operator (`-`, `!`, `~`, `await`).
        _unary_expr: $ => choice($._closed_expr, $.unary_expr, $.await_expr),
        unary_expr: $ => seq(
            field("operator", choice("-", "!", "~")),
            field("operand", $._unary_expr),
        ),
        await_expr: $ => seq(
            "await",
            field("call", choice($.method_call_expr, $.static_method_call_expr)),
        ),

        // A match arm's body: stops above `|` (so `|` always starts the next
        // arm) and forbids a bare nested `match`, while still allowing `let`,
        // `if`, and `;` without parentheses.
        _arm_expr: $ => choice(
            $._arm_sequence_expr,
            alias($._arm_sequence_then_open, $.sequence_expr),
            $._arm_open_expr,
        ),

        _arm_sequence_then_open: $ => binary($._arm_sequence_expr, ";", $._arm_open_expr),

        _arm_open_expr: $ => choice(
            alias($._arm_let, $.let_expr),
            alias($._arm_if, $.if_expr),
        ),

        ...tier("arm_sequence", ";", "bit_xor", "sequence_expr"),

        // `let Point { x, y } = p in x + y`: binds by an irrefutable pattern.
        let_expr: $ => seq(
            "let",
            field("pattern", $.pattern),
            optional(seq(":", field("type", $.type))),
            "=",
            field("init", $._expr),
            "in",
            field("body", $._expr),
        ),

        _arm_let: $ => seq(
            "let",
            field("pattern", $.pattern),
            optional(seq(":", field("type", $.type))),
            "=",
            field("init", $._expr),
            "in",
            field("body", $._arm_expr),
        ),

        if_expr: $ => seq(
            "if",
            field("condition", $._expr),
            "then",
            field("consequence", $._expr),
            "else",
            field("alternative", $._expr),
        ),

        _arm_if: $ => seq(
            "if",
            field("condition", $._expr),
            "then",
            field("consequence", $._expr),
            "else",
            field("alternative", $._arm_expr),
        ),

        // What a postfix operator applies to: every form but the open ones,
        // which need parentheses here.
        _closed_expr: $ => choice(
            $.int_expr,
            $.float_expr,
            $.string_expr,
            $.bool_expr,
            $.array_expr,
            $.lid_expr,
            $.paren_expr,
            $.conversion_expr,
            $.fmt_expr,
            $.include_str_expr,
            $.construction_expr,
            $.case_expr,
            $.index_expr,
            $.method_call_expr,
            $.static_method_call_expr,
            $.dot_expr,
        ),

        // A match in an arm is written in parentheses, or its arms would take
        // the arms after it.
        match_expr: $ => seq(
            "match",
            field("value", $._expr),
            "with",
            optional("|"),
            sep1(field("arm", $.match_arm), "|"),
        ),

        match_arm: $ => seq(
            field("pattern", $.pattern),
            "->",
            field("body", $._arm_expr),
        ),

        // A case is always written with its enum: `List::Cons { head, tail }`.
        // A bare name binds.
        pattern: $ => choice(
            $.hole,
            $.lid,
            $.literal_pattern,
            $.case_pattern,
            $.struct_pattern,
        ),

        literal_pattern: $ => choice(
            seq(optional(field("negative", "-")), field("value", choice($.int_literal, $.float_literal))),
            field("value", choice($.string_literal, "true", "false")),
            seq("(", ")"),
        ),

        // `Color::Rgb { r, g = 0 }` tests the case and the fields it names; a
        // case alone, `Color::Rgb`, matches whatever its fields hold.
        case_pattern: $ => seq(
            field("type", $.tid),
            "::",
            field("case", $.tid),
            optional(seq("{", comma1(field("field", $.field_pattern)), "}")),
        ),

        // `Point { x, y = 0 }`: `x` alone binds the field to its own name.
        struct_pattern: $ => seq(
            field("type", $.tid),
            "{",
            comma(field("field", $.field_pattern)),
            "}",
        ),

        field_pattern: $ => seq(
            field("name", $.lid),
            optional(seq("=", field("pattern", $.pattern))),
        ),

        bool_expr: _ => field("value", choice("true", "false")),

        array_expr: $ => seq("[", comma(field("element", $._expr)), "]"),

        record_field: $ => seq(
            field("name", $.lid),
            "=",
            field("value", $._expr),
        ),

        int_expr: $ => field("value", $.int_literal),
        float_expr: $ => field("value", $.float_literal),
        string_expr: $ => field("value", $.string_literal),
        lid_expr: $ => field("name", choice($.lid, "self")),

        // A block, in parentheses; an empty pair is the unit expression.
        paren_expr: $ => seq("(", optional(field("value", $._expr)), ")"),

        // A primitive type applied to a value converts it.
        conversion_expr: $ => seq(
            field("type", $.primitive_type),
            "(",
            field("value", $._expr),
            ")",
        ),

        // `fmt("first {}, total {}\n", first, total)`: the format's text with
        // each value in place of its `{}`. The format is a literal, so its
        // holes are counted when the program is compiled.
        fmt_expr: $ => seq(
            "fmt",
            "(",
            field("format", $.string_literal),
            repeat(seq(",", field("argument", $._expr))),
            optional(field("trailing_comma", ",")),
            ")",
        ),

        // `include_str("shader.wgsl")`: the UTF-8 text of a file relative to
        // the including source file, loaded when the program is compiled.
        include_str_expr: $ => seq(
            "include_str",
            "(",
            field("path", $.string_literal),
            optional(field("trailing_comma", ",")),
            ")",
        ),

        // `Color::Red`, or with its fields `Color::Rgb { r = 1, g = 2, b = 3 }`.
        case_expr: $ => seq(
            field("type", $.id_type),
            "::",
            field("case", $.tid),
            optional(seq("{", comma1(field("field", $.record_field)), "}")),
        ),

        construction_expr: $ => seq(
            field("type", $.id_type),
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

        // Explicit type arguments follow `::`, since `x.f < y` compares.
        method_call_expr: $ => seq(
            field("receiver", $._closed_expr),
            ".",
            field("method", $.lid),
            optional(seq("::", field("type_arguments", $.type_argument_list))),
            field("arguments", $.argument_list),
        ),

        static_method_call_expr: $ => seq(
            field("receiver", $.id_type),
            "::",
            field("method", $.lid),
            optional(seq(optional("::"), field("type_arguments", $.type_argument_list))),
            field("arguments", $.argument_list),
        ),

        dot_expr: $ => seq(
            field("receiver", $._closed_expr),
            ".",
            field("member", $.lid),
        ),

        //
        // Type specifiers
        //

        type: $ => choice(
            $.id_type, $.primitive_type, $.array_type,
        ),

        id_type: $ => seq(
            field("name", $.tid),
            optional(field("arguments", $.type_argument_list)),
        ),

        primitive_type: _ => choice(
            "Int8", "Int16", "Int32", "Int64",
            "UInt8", "UInt16", "UInt32", "UInt64", "USize",
            "Float32", "Float64", "Bool", "Unit", "Never",
        ),

        // `[3]Int32` holds three inline elements.
        array_type: $ => seq(
            "[",
            field("length", $._expr),
            "]",
            field("element", $.type),
        ),

        //
        // Terminals
        //

        // Identifiers start with a letter or underscore, as in the skeleton.
        // The first actual letter determines the category, even in _12Name.
        tid: _ => /(_[0-9_]*)?[A-Z][a-zA-Z0-9_]*/,
        lid: _ => /(_[0-9_]*)?[a-z][a-zA-Z0-9_]*/,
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

        comment: _ => token(seq("#", /[^\r\n]*/)),

        //
        // Helpers
        //

        formal_list: $ => seq("<", comma1(field("formal", $.formal)), ">"),
        // `T: Show + Eq = Int32` (type parameter) or `n: USize` (compile-time value parameter).
        formal: $ => choice(
            seq(
                field("name", $.tid),
                optional(seq(":", sep1(field("bound", $.type), "+"))),
                optional(seq("=", field("default", $.type))),
            ),
            seq(field("name", $.lid), ":", field("value_type", $.type)),
        ),
        // Scalar comptime value arguments (excluding array prefixes so `<...>` stays conflict-free LR(1)).
        ...tier("arg_add", choice("+", "-"), "arg_mul"),
        ...tier("arg_mul", choice("*", "/", "%"), "arg_unary"),
        _arg_unary_expr: $ => choice(
            $.int_expr,
            $.bool_expr,
            $.lid_expr,
            $.paren_expr,
            $.conversion_expr,
            $.static_method_call_expr,
            alias($._arg_unary_operation, $.unary_expr),
        ),
        _arg_unary_operation: $ => seq(
            field("operator", choice("-", "!", "~")),
            field("operand", $._arg_unary_expr),
        ),
        type_argument_list: $ => seq(
            "<",
            comma1(choice(field("type", $.type), field("value", $._arg_add_expr))),
            ">",
        ),

        param_list: $ => choice($.self_param_list, $.plain_param_list),
        self_param_list: $ => seq(
            "(",
            field("self", "self"),
            optional(choice(
                field("trailing_comma", ","),
                seq(",", comma1($.param)),
            )),
            ")",
        ),
        plain_param_list: $ => seq("(", comma($.param), ")"),
        param: $ => seq(
            field("name", $.lid),
            ":",
            field("type", $.type),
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
 * or the operation `_<name>_operation`, shown as `node_name`. The
 * operation's left operand is the tier itself, so it is left-associative.
 *
 * @param {string} name
 * @param {RuleOrLiteral} operator
 * @param {string} tighter
 * @param {string} [node_name]
 */
function tier(name, operator, tighter, node_name = "binary_expr") {
    return {
        [`_${name}_expr`]: (/** @type {any} */ $) => choice(
            $[`_${tighter}_expr`],
            alias($[`_${name}_operation`], $[node_name]),
        ),
        [`_${name}_operation`]: (/** @type {any} */ $) => binary(
            $[`_${name}_expr`],
            operator,
            $[`_${tighter}_expr`],
        ),
    };
}

/**
 * `left operator right`.
 *
 * @param {RuleOrLiteral} left
 * @param {RuleOrLiteral} operator
 * @param {RuleOrLiteral} right
 */
function binary(left, operator, right) {
    return seq(
        field("left", left),
        field("operator", operator),
        field("right", right),
    );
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
