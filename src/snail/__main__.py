"""The command line: read what is asked, compile it in a session or format
sources, and exit as that went."""

import argparse
import sys
from pathlib import Path
from typing import cast

from . import feedback, vocab
from .compiler import Compiler, Session, SessionConfig, default_output_directory
from .excepts import UserError
from .formatter import format_module
from .parser import Parser

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    compiler = Compiler()
    args = parse_cli_args(compiler, sys.argv[1:])
    try:
        match cast(str, args.command):
            case "fmt":
                format_files(compiler.parser, cast(list[Path], args.paths))
            case "build":
                print(Session(compiler, session_config(args)).bundle.entry)
            case "run":
                raise SystemExit(Session(compiler, session_config(args)).run())
            case command:
                raise NotImplementedError(command)
    except UserError as error:
        feedback.print(error.message, id=error.id, loc=error.loc)
        raise SystemExit(1) from None
    except (OSError, UnicodeError) as error:
        feedback.print(str(error), id="io-failed")
        raise SystemExit(1) from None


def parse_cli_args(compiler: Compiler, argv: list[str]) -> argparse.Namespace:
    """The command, and what it is given."""
    command_line = argparse.ArgumentParser(
        description="Compile a Snail entry struct to Wasm, or format Snail sources."
    )
    commands = command_line.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        help_ = f"{command.capitalize()} a Snail program"
        configure_arguments(commands.add_parser(command, help=help_), compiler.parser)
    formatting = commands.add_parser("fmt", help="Format Snail sources in place")
    formatting.add_argument("paths", nargs="+", type=Path, help="Snail source file")
    return command_line.parse_args(argv)


def session_config(args: argparse.Namespace) -> SessionConfig:
    path, entry = cast(Path, args.path), cast(str, args.entry)
    return SessionConfig(
        path,
        entry,
        default_output_directory(path, entry),
        cast(vocab.Arch, args.arch),
        cast(vocab.Target, args.target),
    )


def format_files(parser: Parser, paths: list[Path]) -> None:
    """Write each source over with its formatted text."""
    for path in paths:
        source = feedback.Module(path, path.read_text(encoding="utf-8"))
        path.write_text(format_module(parser.parse(source)), encoding="utf-8")


#
# Shared command arguments
#


def configure_arguments(command: argparse.ArgumentParser, parser: Parser) -> None:
    def entry_struct(text: str) -> str:
        if not parser.is_type_identifier(text):
            raise argparse.ArgumentTypeError(f"{text!r} is not a type identifier")
        return text

    command.add_argument("path", type=Path, help="Snail source file")
    command.add_argument(
        "entry", type=entry_struct, help="class containing static main()"
    )
    command.add_argument(
        "--target", choices=("nodejs", "browser"), default=SessionConfig.target
    )
    command.add_argument(
        "--arch",
        choices=("wasm32", "wasm64"),
        default=SessionConfig.arch,
        help="how wide an address is; USize follows it",
    )


if __name__ == "__main__":
    main()
