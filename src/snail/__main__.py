"""The command line: read what is asked, compile it in a session, and exit as
that went."""

import argparse
import sys
from pathlib import Path
from typing import cast

from . import vocab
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
                print(session.emit())
            case "run" if config.emit == "bundle":
                raise SystemExit(session.run())
            case "run":
                print(session.emit())
            case _:
                raise NotImplementedError(command)
    except UserError as error:
        fail(f"{error.loc.as_link()}: error[{error.id}]: {error.message}")
    except (OSError, UnicodeError) as error:
        fail(str(error))


def parse_cli_args(
    compiler: Compiler,
    argv: list[str],
) -> tuple[str, SessionConfig]:
    """The command, and the config of the session it asks for. `--emit` other
    than `bundle` writes that stage, for `run` as for `build`."""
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
        cast(vocab.Emit, args.emit),
    )
    return cast(str, args.command), config


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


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
    parser.add_argument(
        "--emit", choices=("ast", "lir", "wat", "bundle"), default=SessionConfig.emit
    )


if __name__ == "__main__":
    main()
