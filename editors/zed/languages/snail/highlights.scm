; Of the patterns that capture a node, the last one colors it.

(comment) @comment

(string_literal) @string

[
  (int_literal)
  (float_literal)
] @number

[
  "true"
  "false"
] @boolean

; The grammar's reserved words but the booleans and `Fn`.
[
  "struct"
  "enum"
  "trait"
  "impl"
  "for"
  "def"
  "let"
  "self"
  "export"
  "import"
  "fmt"
  "match"
  "and"
  "or"
  "if"
  "else"
  "extern"
  "from"
] @keyword

[
  "+"
  "-"
  "*"
  "/"
  "%"
  "=="
  "!="
  "<"
  "<="
  ">"
  ">="
  "<<"
  ">>"
  "&"
  "^"
  "|"
  "||"
  "!"
  "~"
  "="
  ":="
  "=>"
  "->"
] @operator

[
  "("
  ")"
  "["
  "]"
  "{"
  "}"
] @punctuation.bracket

[
  ","
  "."
  ":"
  ";"
] @punctuation.delimiter

(param
  name: (identifier) @variable.parameter)

(lambda_param
  name: (identifier) @variable.parameter)

(binder
  name: (identifier) @variable.parameter)

(struct_expr
  field: (param
    name: (identifier) @property))

(enum_case
  field: (param
    name: (identifier) @property))

(record_type
  field: (param
    name: (identifier) @property))

(record_field
  name: (identifier) @property)

(field_pattern
  name: (identifier) @property)

(dot_expr
  member: (identifier) @property)

(def
  name: (identifier) @function
  params: (_))

(extern_def
  name: (identifier) @function)

(call_expr
  callee: (name_expr
    name: (identifier) @function))

(method_call_expr
  method: (identifier) @function.method)

; Every name is an identifier, and the grammar does not say which name is a
; type. By convention a type, a trait or a case is capitalized.
((identifier) @type
  (#match? @type "^[_0-9]*[A-Z]"))

((identifier) @type.builtin
  (#any-of? @type.builtin
    "i8" "i16" "i32" "i64" "u8" "u16" "u32" "u64" "usize" "f32" "f64" "string"
    "bool" "unit"))

"Fn" @type.builtin
