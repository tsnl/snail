"""The command line: read what is asked, compile it in a session, and exit as
that went."""

import argparse
import sys
from pathlib import Path
from typing import cast

from . import feedback, vocab
from .compiler import Compiler, Session, SessionConfig, default_output_directory
from .excepts import UserError

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    compiler = Compiler()
    command, config = parse_cli_args(compiler, sys.argv[1:])
    session = Session(compiler, config)
    try:
        match command:
            case "build":
                print(session.bundle.entry)
            case "run":
                raise SystemExit(session.run())
            case _:
                raise NotImplementedError(command)
    except UserError as error:
        feedback.print(error.message, kind="error", loc=error.loc, id=error.id)
        raise SystemExit(1) from None
    except (OSError, UnicodeError) as error:
        feedback.print(str(error), kind="error")
        raise SystemExit(1) from None


def parse_cli_args(
    compiler: Compiler,
    argv: list[str],
) -> tuple[str, SessionConfig]:
    """The command, and the config of the session it asks for."""
    command_line = argparse.ArgumentParser(
        description="Compile a Snail entry struct to Wasm."
    )
    commands = command_line.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        help_ = f"{command.capitalize()} a Snail program"
        configure_arguments(commands.add_parser(command, help=help_))
    args = command_line.parse_args(argv)
    path, entry = cast(Path, args.path), cast(str, args.entry)
    if not compiler.parser.is_type_identifier(entry):
        command_line.error("entry struct must be a type identifier")
    config = SessionConfig(
        path,
        entry,
        default_output_directory(path, entry),
        cast(vocab.Arch, args.arch),
        cast(vocab.Target, args.target),
    )
    return cast(str, args.command), config


#
# Shared command arguments
#


def configure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", type=Path, help="Snail source file")
    parser.add_argument("entry", help="class containing static main()")
    parser.add_argument(
        "--target", choices=("nodejs", "browser"), default=SessionConfig.target
    )
    parser.add_argument(
        "--arch",
        choices=("wasm32", "wasm64"),
        default=SessionConfig.arch,
        help="how wide an address is; USize follows it",
    )


if __name__ == "__main__":
    main()
