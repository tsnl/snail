# TODO

Code

- `__main__.py`
    - Improve subcommand description and registration
- `lower.py`
    - Not sure I love this:

        > What is lowered is thrown away: the errors are what it is for.

        I recognize that we don't want to process anything with this. However, I think it still makes sense to assemble a program-wide data structure containing the lowered declarations' data.

        What do production compilers do here?

    - What if `main` requires template parameters?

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
