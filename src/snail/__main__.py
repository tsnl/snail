"""The command line: read what is asked, build or run a program or format
sources, and exit as that went."""

import argparse
import sys
from pathlib import Path
from typing import Literal, cast, get_args

from . import dist, feedback
from .compiler import Arch, Config, build, default_output_directory
from .feedback import UserError
from .formatter import format_module
from .parser import Parser

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    parser = Parser()
    args = parse_cli_args(sys.argv[1:])
    try:
        match cast(Literal["fmt", "build", "run"], args.command):
            case "fmt":
                format_files(parser, cast(list[Path], args.paths))
            case "build":
                config = config_of(args)
                build(parser, config)
                print(dist.entry(config.output, "nodejs"))
            case "run":
                config = config_of(args)
                build(parser, config)
                target = cast(dist.Target, args.target)
                raise SystemExit(dist.execute(config.output, target))
    except UserError as error:
        feedback.print(error.message, id=error.id, loc=error.loc)
        raise SystemExit(1) from None
    except dist.ToolFailed as error:
        feedback.print(str(error), id="tool-failed")
        raise SystemExit(1) from None
    except (OSError, UnicodeError) as error:
        feedback.print(str(error), id="io-failed")
        raise SystemExit(1) from None


#
# Commands
#


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    """The command, and what it is given."""
    command_line = argparse.ArgumentParser(
        description="Compile a Snail program, which starts at its main, to Wasm,"
        " or format Snail sources."
    )
    commands = command_line.add_subparsers(dest="command", required=True)
    building = commands.add_parser("build", help="Build a Snail program")
    configure_arguments(building)
    running = commands.add_parser("run", help="Run a Snail program")
    configure_arguments(running)
    running.add_argument(
        "--target",
        choices=get_args(dist.Target),
        default="nodejs",
        help="run it under NodeJS, or serve its page to a browser",
    )
    formatting = commands.add_parser("fmt", help="Format Snail sources in place")
    formatting.add_argument("paths", nargs="+", type=Path, help="Snail source file")
    return command_line.parse_args(argv)


def config_of(args: argparse.Namespace) -> Config:
    path = cast(Path, args.path)
    return Config(
        path,
        default_output_directory(path),
        cast(Arch, args.arch),
    )


def format_files(parser: Parser, paths: list[Path]) -> None:
    """Write each source over with its formatted text."""
    for path in paths:
        source = feedback.Module(path, path.read_text(encoding="utf-8"))
        path.write_text(format_module(parser.parse(source)), encoding="utf-8")


#
# Shared command arguments
#


def configure_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("path", type=Path, help="Snail source file with a main")
    command.add_argument(
        "--arch",
        choices=get_args(Arch),
        default=Config.arch,
        help="how wide an address is; usize follows it",
    )


if __name__ == "__main__":
    main()
