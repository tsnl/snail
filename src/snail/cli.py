"""The command line: read what is asked, hand it to a session, and exit as it
went."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from . import vocab
from .config import Config, default_output_directory
from .excepts import UserError
from .parser import Parser
from .session import Session

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    command_line = argparse.ArgumentParser(
        description="Compile a Snail entry struct to Wasm."
    )
    commands = command_line.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        help_ = f"{command.capitalize()} a Snail program"
        configure_arguments(commands.add_parser(command, help=help_))
    options, parser = Options.of(command_line.parse_args()), Parser()
    if not parser.is_type_identifier(options.config.entry):
        command_line.error("entry struct must be a type identifier")
    try:
        dispatch(options, parser)
    except UserError as error:
        message = f"{error.loc.as_link()}: error[{error.id}]: {error.message}\n"
        command_line.exit(1, message)
    except (OSError, UnicodeError) as error:
        command_line.exit(1, f"{error}\n")


@dataclass(frozen=True)
class Options:
    command: str
    config: Config

    @staticmethod
    def of(args: argparse.Namespace) -> Options:
        path, entry = cast(Path, args.path), cast(str, args.entry)
        config = Config(
            path,
            entry,
            default_output_directory(path, entry),
            cast(vocab.Arch, args.arch),
            cast(vocab.Target, args.target),
            cast(vocab.Emit, args.emit),
        )
        return Options(cast(str, args.command), config)


def dispatch(options: Options, parser: Parser) -> None:
    """Go as far as `--emit` asks and print where that is written. `run`
    runs the bundle instead, and exits as it does."""
    session = Session(options.config, parser)
    if options.command == "run" and options.config.emit == "bundle":
        raise SystemExit(session.run())
    print(session.emit())


#
# Shared command arguments
#


def configure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", type=Path, help="Snail source file")
    parser.add_argument("entry", help="class containing static main()")
    parser.add_argument(
        "--target", choices=("nodejs", "browser"), default=Config.target
    )
    parser.add_argument(
        "--arch",
        choices=("wasm32", "wasm64"),
        default=Config.arch,
        help="how wide an address is; USize follows it",
    )
    parser.add_argument(
        "--emit", choices=("ast", "lir", "wat", "bundle"), default=Config.emit
    )


if __name__ == "__main__":
    main()
