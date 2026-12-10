"""Parse, check, lower, and compile Volute programs."""

import argparse
from hashlib import sha256
from pathlib import Path
from pprint import pformat
from typing import cast

from . import dist, mir, tir, vocab, wasm
from .excepts import InternalError, UserError
from .parser import Parser

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    args_parser = argparse.ArgumentParser(
        description="Compile a Volute entry struct to WebAssembly."
    )
    commands = args_parser.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        subparser = commands.add_parser(
            command, help=f"{command.capitalize()} a Volute program"
        )
        configure_arguments(subparser)
    args = args_parser.parse_args()
    path = cast(Path, args.path)
    entry = cast(str, args.entry)
    command = cast(str, args.command)
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    directory = Path("build/volute") / f"{path.stem}-{digest}-{entry}"
    output = directory / entry
    parser = Parser()
    try:
        parsed = parser.parse_program(path)
        entry_file = parsed.modules[parsed.entry]
        write_output(
            output.with_suffix(".ast"), pformat(entry_file, sort_dicts=False) + "\n"
        )
        checked = tir.elaborate(parsed, entry)
        lowered = mir.lower(checked)
        binary = wasm.emit(lowered)
        bundle = dist.build(
            binary,
            output,
            cast(vocab.Target, args.target),
            cast(vocab.OptLevel, args.opt_level),
            entry_file.loc,
        )
        if command == "run":
            raise SystemExit(dist.execute(bundle, entry_file.loc))
        print(bundle.entry)
    except UserError as error:
        args_parser.exit(
            1, f"{error.loc.as_link()}: error[{error.id}]: {error.message}\n"
        )
    except InternalError as error:
        where = f"{error.loc.as_link()}: " if error.loc is not None else ""
        args_parser.exit(2, f"{where}internal compiler error: {error.message}\n")
    except (OSError, UnicodeError) as error:
        args_parser.exit(1, f"{error}\n")


#
# Shared command arguments
#


def configure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", type=Path, help="Volute source file")
    parser.add_argument("entry", help="struct containing static main()")
    parser.add_argument("--target", choices=("nodejs", "browser"), default="nodejs")
    parser.add_argument(
        "-O",
        dest="opt_level",
        choices=("0", "1", "2", "3", "4", "s", "z"),
        default="0",
        help="optimization level forwarded to wasm-opt (0 skips wasm-opt)",
    )


#
# Output files
#


def write_output(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
