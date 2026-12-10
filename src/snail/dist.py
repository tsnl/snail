"""Write browser/Node bundles and execute them."""

import html
import json
import shutil
import subprocess
import textwrap
import webbrowser
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

from . import vocab
from .excepts import UserError
from .source import Cursor, File, Loc, Span

__all__ = ["FEATURES", "Bundle", "build", "execute"]


#
# Public API
#


@dataclass(frozen=True)
class Bundle:
    wasm: Path
    entry: Path


def build(
    binary: bytes,
    output: Path,
    target: vocab.Target,
    opt_level: vocab.OptLevel = "0",
    loc: Loc | None = None,
) -> Bundle:
    """Write `<output>.wasm`, the target's runtime modules, and an entry beside them.

    The entry is `main.mjs` for NodeJS and `<output>.html` for the browser.
    When `opt_level` is not `"0"`, optimizes `<output>.wasm` in place with `wasm-opt`.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    wasm_path = output.with_suffix(".wasm")
    wasm_path.write_bytes(binary)
    if opt_level != "0":
        optimize(wasm_path, opt_level, loc)
    for module in ("common", target):
        name = f"snail_runtime_{module}.mjs"
        shutil.copyfile(Path(__file__).with_name(name), output.with_name(name))
    start = START.format(target=target, wasm=json.dumps("./" + wasm_path.name))
    if target == "nodejs":
        entry = output.with_name("main.mjs")
        entry.write_text(start, encoding="utf-8")
    else:
        entry = output.with_suffix(".html")
        entry.write_text(
            PAGE.format(title=html.escape(output.name), start=start), encoding="utf-8"
        )
    return Bundle(wasm_path, entry)


def execute(bundle: Bundle, loc: Loc) -> int:
    if bundle.entry.suffix == ".mjs":
        try:
            return subprocess.run(
                ("node", str(bundle.entry.resolve())),
                check=False,
            ).returncode
        except OSError as error:
            raise UserError(loc, "tool-failed", f"cannot run node: {error}") from error
        except KeyboardInterrupt:
            return 130
    handler = partial(
        SimpleHTTPRequestHandler, directory=str(bundle.entry.parent.resolve())
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/{quote(bundle.entry.name)}"
        print(f"Serving {url} (Ctrl-C to stop)", flush=True)
        webbrowser.open(url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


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


def optimize(wasm_path: Path, level: vocab.OptLevel, loc: Loc | None) -> None:
    zero = Cursor(0, 0, 0)
    error_loc = loc or Loc(File(wasm_path, ""), Span(zero, zero))
    command = (
        "wasm-opt",
        str(wasm_path),
        "-o",
        str(wasm_path),
        f"-O{level}",
        *FEATURES,
    )
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise UserError(
            error_loc, "tool-failed", f"cannot run wasm-opt: {error}"
        ) from error
    if result.returncode:
        raise UserError(
            error_loc,
            "tool-failed",
            f"wasm-opt failed:\n{result.stderr.strip() or result.stdout.strip()}",
        )


#
# Entry points
#


START = textwrap.dedent(
    """\
    import {{ instantiate, reportLeaks }} from "./snail_runtime_{target}.mjs";

    const instance = await instantiate(new URL({wasm}, import.meta.url));
    instance.exports.main();
    reportLeaks(instance);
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
