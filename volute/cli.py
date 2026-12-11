"""Parse, check, lower, compile, and format Volute programs."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from pprint import pformat
from typing import Literal, cast

from . import dist, formatter, mir, tir, vocab
from .excepts import InternalError, UserError
from .parser import Parser

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    args_parser = build_arg_parser()
    args = parse_cli_args(args_parser)
    parser = Parser()
    try:
        match args:
            case CompileArgs():
                run_compiler(parser, args)
            case FormatArgs():
                run_format(parser, args)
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
# Commands
#


def run_compiler(parser: Parser, args: CompileArgs) -> None:
    src_root = Path.cwd() / "src"
    parsed = parser.parse_program(args.path, src_root)
    entry_file = parsed.modules[parsed.entry]
    write_output(
        args.output.with_suffix(".ast"), pformat(entry_file, sort_dicts=False) + "\n"
    )
    checked = tir.elaborate(parsed, args.entry, args.config)
    lowered = mir.lower(checked)
    bundle = dist.build(
        lowered,
        args.output,
        args.config.host,
        args.opt_level,
        entry_file.loc,
        emit_only=args.emit_c,
        extra_sources=args.extra_sources,
        extra_cflags=args.extra_cflags,
        extra_ldflags=args.extra_ldflags,
        cc=args.cc,
    )
    if args.command == "run":
        raise SystemExit(dist.execute(bundle, entry_file.loc))
    print(bundle.entry)


def run_format(parser: Parser, args: FormatArgs) -> None:
    changed = formatter.format_files(
        args.paths, parser.tree_sitter_parser, check=args.check
    )
    if args.check and changed:
        for path in changed:
            print(path)
        raise SystemExit(1)


#
# Arguments
#


type CliArgs = CompileArgs | FormatArgs


@dataclass(frozen=True)
class CompileArgs:
    command: Literal["build", "run"]
    path: Path
    entry: str
    output: Path
    config: vocab.BuildConfig
    opt_level: vocab.OptLevel
    emit_c: bool
    extra_sources: tuple[Path, ...]
    extra_cflags: tuple[str, ...]
    extra_ldflags: tuple[str, ...]
    cc: str | None

    @staticmethod
    def from_argparse_namespace(args: argparse.Namespace) -> CompileArgs:
        command = cast(Literal["build", "run"], args.command)
        path = cast(Path, args.path)
        entry = cast(str, args.entry)
        digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
        output = Path("build/volute") / f"{path.stem}-{digest}-{entry}" / entry
        target = cast(vocab.Target, args.target)
        arch = cast(vocab.Arch | None, args.arch)
        return CompileArgs(
            command=command,
            path=path,
            entry=entry,
            output=output,
            config=vocab.build_config(target, arch),
            opt_level=cast(vocab.OptLevel, args.opt_level),
            emit_c=cast(bool, getattr(args, "emit_c", False)),
            extra_sources=tuple(cast(list[Path], args.link)),
            extra_cflags=tuple(cast(list[str], args.cflag)),
            extra_ldflags=tuple(cast(list[str], args.ldflag)),
            cc=cast(str | None, args.cc),
        )


@dataclass(frozen=True)
class FormatArgs:
    paths: tuple[Path, ...]
    check: bool

    @staticmethod
    def from_argparse_namespace(args: argparse.Namespace) -> FormatArgs:
        paths = tuple(cast(list[Path], args.paths)) or (Path("."),)
        return FormatArgs(paths=paths, check=cast(bool, args.check))


def parse_cli_args(args_parser: argparse.ArgumentParser) -> CliArgs:
    raw = args_parser.parse_args()
    if cast(str, raw.command) == "format":
        return FormatArgs.from_argparse_namespace(raw)
    return CompileArgs.from_argparse_namespace(raw)


def build_arg_parser() -> argparse.ArgumentParser:
    args_parser = argparse.ArgumentParser(
        description="Compile or format Volute programs."
    )
    commands = args_parser.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        subparser = commands.add_parser(
            command, help=f"{command.capitalize()} a Volute program"
        )
        configure_compile_arguments(subparser, is_build=command == "build")
    configure_format_arguments(
        commands.add_parser("format", help="Format Volute source files in place")
    )
    return args_parser


def configure_compile_arguments(
    parser: argparse.ArgumentParser, *, is_build: bool = False
) -> None:
    parser.add_argument("path", type=Path, help="Volute source file")
    parser.add_argument(
        "--entry",
        default="Main",
        help="struct containing static main() (default: Main)",
    )
    parser.add_argument(
        "--target",
        choices=vocab.TARGETS,
        default="native",
        help="target host platform (default: native)",
    )
    parser.add_argument(
        "--arch",
        choices=vocab.ARCHES,
        default=None,
        help="target architecture (defaults to host arch for native, wasm32 for browser)",
    )
    parser.add_argument(
        "-O",
        dest="opt_level",
        choices=("0", "1", "2", "3", "s", "z"),
        default="0",
        help="optimization level forwarded to the C/Emscripten compiler",
    )
    parser.add_argument(
        "--link",
        type=Path,
        action="append",
        default=[],
        help="additional C source file to compile and link (repeatable)",
    )
    parser.add_argument(
        "--cflag",
        action="append",
        default=[],
        help="additional C compiler flag (repeatable)",
    )
    parser.add_argument(
        "--ldflag",
        action="append",
        default=[],
        help="additional linker flag (repeatable)",
    )
    parser.add_argument(
        "--cc",
        default=None,
        help="override C / Emscripten compiler executable",
    )
    if is_build:
        parser.add_argument(
            "--emit-c",
            action="store_true",
            help="emit <output>.c, <output>.h, and build.ninja without running ninja",
        )


def configure_format_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Volute source files or directories (defaults to current directory)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether files are formatted without modifying them",
    )


#
# Output files
#


def write_output(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
