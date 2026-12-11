"""Parse, check, lower, compile, and format Volute programs."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from pprint import pformat
from typing import cast

from . import dist, mir, source, tir, vocab, wasm
from .excepts import InternalError, UserError
from .formatter import format_source
from .parser import Parser

__all__ = ["main"]


#
# Public API
#


def main() -> None:
    args_parser = argparse.ArgumentParser(
        description="Compile or format Volute programs."
    )
    commands = args_parser.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        subparser = commands.add_parser(
            command, help=f"{command.capitalize()} a Volute program"
        )
        configure_arguments(subparser)
    formatting = commands.add_parser(
        "format", help="Format Volute source files in place"
    )
    formatting.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Volute source files or directories (defaults to current directory)",
    )
    formatting.add_argument(
        "--check",
        action="store_true",
        help="Check whether files are formatted without modifying them",
    )
    args = args_parser.parse_args()
    command = cast(str, args.command)
    parser = Parser()
    try:
        if command == "format":
            targets = collect_volute_files(cast(list[Path], args.paths))
            check = cast(bool, args.check)
            changed = format_files(parser, targets, check=check)
            if check and changed:
                for path in changed:
                    print(path)
                raise SystemExit(1)
            return
        run_compiler(parser, args, command)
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


def run_compiler(parser: Parser, args: argparse.Namespace, command: str) -> None:
    path = cast(Path, args.path)
    entry = cast(str, args.entry)
    digest = sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    directory = Path("build/volute") / f"{path.stem}-{digest}-{entry}"
    output = directory / entry
    parsed = parser.parse_program(path)
    entry_file = parsed.modules[parsed.entry]
    write_output(
        output.with_suffix(".ast"), pformat(entry_file, sort_dicts=False) + "\n"
    )
    config = vocab.BuildConfig(
        host=cast(vocab.Target, args.target),
        arch=cast(vocab.Arch, args.arch),
    )
    checked = tir.elaborate(parsed, entry, config)
    lowered = mir.lower(checked)
    binary = wasm.emit(lowered)
    bundle = dist.build(
        binary,
        output,
        config.host,
        cast(vocab.OptLevel, args.opt_level),
        entry_file.loc,
    )
    if command == "run":
        raise SystemExit(dist.execute(bundle, entry_file.loc))
    print(bundle.entry)


def format_files(
    parser: Parser, paths: list[Path], *, check: bool = False
) -> list[Path]:
    changed: list[Path] = []
    for path in paths:
        original = path.read_bytes().decode("utf-8")
        formatted = format_source(
            source.File(path, original), parser.tree_sitter_parser
        )
        if formatted != original:
            changed.append(path)
            if not check:
                path.write_text(formatted, encoding="utf-8")
    return changed


def collect_volute_files(paths: list[Path]) -> list[Path]:
    roots = paths or [Path(".")]
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        candidates = walk_volute_files(root) if root.is_dir() else [root]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)
    return found


def walk_volute_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
        )
        base = Path(current)
        for name in sorted(files):
            if name.endswith(".volute"):
                found.append(base / name)
    return found


SKIP_DIRS = frozenset({"build", "dist", "node_modules", "__pycache__"})


#
# Shared command arguments
#


def configure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", type=Path, help="Volute source file")
    parser.add_argument("entry", help="struct containing static main()")
    parser.add_argument("--target", choices=("nodejs", "browser"), default="nodejs")
    parser.add_argument(
        "--arch",
        choices=("wasm32", "wasm64"),
        default="wasm32",
        help="target WebAssembly architecture (default: wasm32)",
    )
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
