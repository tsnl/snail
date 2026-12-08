"""Packaging a program's Wasm text into a bundle that NodeJS or a browser runs,
and running it."""

import html
import json
import shutil
import subprocess
import textwrap
import webbrowser
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal, cast, get_args
from urllib.parse import quote

from . import feedback

__all__ = [
    "FEATURES",
    "Target",
    "ToolFailed",
    "build",
    "entry",
    "execute",
    "output_file",
]


#
# Public API
#


# A plain assignment, not a `type` statement, so that the command line can read
# its values.
Target = Literal["nodejs", "browser"]


def build(output: Path) -> None:
    """Assemble <output>.wat into <output>.wasm, and write beside it the runtime
    modules and an entry for each target."""
    assemble(output)
    copy_runtime(output)
    write_entries(output)


def output_file(output: Path, suffix: str) -> Path:
    """One of a program's files: its name and the suffix, so that a name
    with a dot in it, `example.part`, keeps all of it."""
    return output.with_name(output.name + suffix)


def execute(output: Path, target: Target) -> int:
    """Start the program on the target, and answer the status it exits with."""
    match target:
        case "nodejs":
            return run_with_node(entry(output, target))
        case "browser":
            serve_page(entry(output, target))
            return 0


def entry(output: Path, target: Target) -> Path:
    """The file that starts the program on the target."""
    match target:
        case "nodejs":
            return output.with_name("main.mjs")
        case "browser":
            return output_file(output, ".html")


class ToolFailed(Exception):
    """A tool that a build or a run needs failed, or could not start."""


#
# Tool invocation
#


# Every Wasm feature Node and browsers run: not custom descriptors, whose exact
# references they reject, nor the compact import section they cannot read.
FEATURES = (
    "--all-features",
    "--disable-custom-descriptors",
    "--disable-compact-imports",
)


def assemble(output: Path) -> None:
    wat, wasm = output_file(output, ".wat"), output_file(output, ".wasm")
    run(("wasm-opt", str(wat), "-o", str(wasm), "-O1", *FEATURES))


def copy_runtime(output: Path) -> None:
    for module in ("common", *get_args(Target)):
        name = f"snail_runtime_{module}.mjs"
        shutil.copyfile(Path(__file__).with_name(name), output.with_name(name))


def write_entries(output: Path) -> None:
    for target in cast(tuple[Target, ...], get_args(Target)):
        entry(output, target).write_text(entry_text(output, target), encoding="utf-8")


def entry_text(output: Path, target: Target) -> str:
    wasm = json.dumps("./" + output_file(output, ".wasm").name)
    start = START.format(target=target, wasm=wasm)
    match target:
        case "nodejs":
            return start
        case "browser":
            return PAGE.format(title=html.escape(output.name), start=start)


def run_with_node(script: Path) -> int:
    command = ("node", str(script.resolve()))
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as error:
        raise ToolFailed(f"cannot run node: {error}") from error
    except KeyboardInterrupt:
        return 130


def serve_page(page: Path) -> None:
    directory = str(page.parent.resolve())
    handler = partial(SimpleHTTPRequestHandler, directory=directory)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/{quote(page.name)}"
        feedback.print(f"Serving {url} (Ctrl-C to stop)", id="serving-page")
        webbrowser.open(url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


def run(command: tuple[str, ...]) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise ToolFailed(f"cannot run {command[0]}: {error}") from error
    if result.returncode:
        output = result.stderr.strip() or result.stdout.strip()
        raise ToolFailed(f"{command[0]} failed:\n{output}")


#
# Entry points
#

# Instantiate the program with the target's runtime and start it.
START = textwrap.dedent(
    """\
    import {{ instantiate }} from "./snail_runtime_{target}.mjs";

    const instance = await instantiate(new URL({wasm}, import.meta.url));
    instance.exports.main();
    """
)

PAGE = textwrap.dedent(
    """\
    <!doctype html>
    <meta charset="utf-8">
    <title>{title}</title>
    <pre id="output"></pre>
    <script type="module">
    {start}</script>
    """
)
