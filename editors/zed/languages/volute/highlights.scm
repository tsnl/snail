; Of the patterns that capture a node, the last one colors it.

(tid) @type

(primitive_type) @type.builtin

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

; The grammar's reserved words but the booleans.
[
  "struct"
  "enum"
  "self"
  "trait"
  "impl"
  "for"
  "def"
  "noa"
  "var"
  "export"
  "import"
  "derive"
  "fmt"
  "include_str"
  "match"
  "with"
  "and"
  "or"
  "if"
  "then"
  "else"
  "extern"
  "intrinsic"
  "from"
  "while"
  "do"
  "loop"
  (break_expr)
  (continue_expr)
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
  "!"
  "~"
  "="
  "<-"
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
  "::"
  ";"
] @punctuation.delimiter

(formal_list
  [
    "<"
    ">"
  ] @punctuation.bracket)

(type_argument_list
  [
    "<"
    ">"
  ] @punctuation.bracket)

(param
  name: (lid) @variable.parameter)

(field_decl
  declaration: (param
    name: (lid) @property))

(record_type
  (param
    name: (lid) @property))

(record_field
  name: (lid) @property)

(field_pattern
  name: (lid) @property)

(dot_expr
  member: (lid) @property)

(def
  name: (lid) @function)

(abstract_def
  name: (lid) @function)

(extern_def
  name: (lid) @function)

(intrinsic_def
  name: (lid) @function)

(method_call_expr
  method: (lid) @function.method)

(static_method_call_expr
  method: (lid) @function.method)
