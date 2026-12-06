# TODO

Code

- `cli.py`
    - Move `Options` into `config.py`
    - Improve subcommand description and registration
    - Make `Options.emit` map to a `Literal[...]`.
- `modules.py`
    - Do we need this? Is this the right name?
    - Library discovery is eager rather than on-demand.

Language

- In `shapes.snail`, `Cons` has a boxed tail, instead of an optionally boxed tail.
  Why can't we do better?

    ```
    # Before:
    enum List<T: Any> = Nil | Cons { head: T, tail: &List<T> }

    # After?
    struct Cons<T: Any> { head: T, tail: List<T> }
    type List<T: Any> = Option<&Cons<T>>

    # If I write `List.None`, is this valid?

    # If I write `List.Some(Cons { ... })`, isn't that ugly? Can we instead write something like
    #   type Cons = |T: Any| Option(struct { ... })
    # or
    #   type List<T: Any> = Nil | &Cons { head: T, tail: List<T> }
    ```
