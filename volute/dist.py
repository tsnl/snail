"""Emit C11 sources and compile native or browser executables."""

import html
import os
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

from . import c, mir, vocab
from .excepts import UserError
from .source import Cursor, File, Loc, Span

__all__ = ["Bundle", "build", "execute", "runtime_dir"]


#
# Public API
#


@dataclass(frozen=True)
class Bundle:
    c_source: Path
    header: Path
    entry: Path


def runtime_dir() -> Path:
    return Path(__file__).with_name("runtime")


def build(
    program: mir.Program,
    output: Path,
    target: vocab.Target,
    opt_level: vocab.OptLevel = "0",
    loc: Loc | None = None,
    *,
    emit_only: bool = False,
    extra_sources: tuple[Path, ...] = (),
    cc: str | None = None,
) -> Bundle:
    """Write `<output>.c` and `<output>.h`, and optionally compile and link them."""
    output.parent.mkdir(parents=True, exist_ok=True)
    c_path = output.with_suffix(".c")
    h_path = output.with_suffix(".h")
    error_loc = default_loc(c_path, loc)
    try:
        unit = c.emit(program)
    except ValueError as error:
        raise UserError(error_loc, "extern-signature", str(error)) from error
    c_path.write_text(unit.source, encoding="utf-8")
    h_path.write_text(unit.header, encoding="utf-8")
    if emit_only:
        return Bundle(c_path, h_path, c_path)
    if target == "native":
        entry = compile_native(c_path, output, opt_level, extra_sources, cc, error_loc)
    else:
        entry = compile_browser(
            c_path, output, program.arch, opt_level, extra_sources, cc, error_loc
        )
    return Bundle(c_path, h_path, entry)


def execute(bundle: Bundle, loc: Loc) -> int:
    if bundle.entry.suffix == ".html":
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
    try:
        return subprocess.run((str(bundle.entry.resolve()),), check=False).returncode
    except OSError as error:
        raise UserError(
            loc, "tool-failed", f"cannot run {bundle.entry}: {error}"
        ) from error
    except KeyboardInterrupt:
        return 130


#
# C and Emscripten compilation
#


def compile_native(
    c_path: Path,
    output: Path,
    opt_level: vocab.OptLevel,
    extra_sources: tuple[Path, ...],
    cc: str | None,
    loc: Loc,
) -> Path:
    compiler = resolve_c_compiler(cc, loc)
    rt = runtime_dir()
    entry = output.with_suffix(".exe") if os.name == "nt" else output
    command = (
        compiler,
        "-std=c11",
        f"-O{opt_level}",
        f"-I{rt}",
        str(c_path),
        str(rt / "volute_runtime_core.c"),
        str(rt / "volute_runtime_native.c"),
        str(rt / "volute_main.c"),
        *(str(src) for src in extra_sources),
        "-lm",
        "-o",
        str(entry),
    )
    run_tool(command, compiler, loc)
    return entry


def compile_browser(
    c_path: Path,
    output: Path,
    arch: vocab.Arch,
    opt_level: vocab.OptLevel,
    extra_sources: tuple[Path, ...],
    cc: str | None,
    loc: Loc,
) -> Path:
    compiler = cc or os.environ.get("EMCC") or "emcc"
    rt = runtime_dir()
    js_path = output.with_suffix(".js")
    flags: list[str] = [
        "-std=c11",
        f"-O{opt_level}",
        f"-I{rt}",
        "-sJSPI=1",
        "-sALLOW_MEMORY_GROWTH=1",
    ]
    if arch == "wasm64":
        flags.append("-sMEMORY64=1")
    command = (
        compiler,
        *flags,
        str(c_path),
        str(rt / "volute_runtime_core.c"),
        str(rt / "volute_runtime_browser.c"),
        str(rt / "volute_main.c"),
        *(str(src) for src in extra_sources),
        "-o",
        str(js_path),
    )
    run_tool(command, compiler, loc)
    entry = output.with_suffix(".html")
    entry.write_text(
        PAGE.format(title=html.escape(output.name), script=html.escape(js_path.name)),
        encoding="utf-8",
    )
    return entry


def resolve_c_compiler(cc: str | None, loc: Loc) -> str:
    if cc is not None:
        return cc
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    for candidate in ("clang", "cc", "gcc"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    raise UserError(
        loc,
        "tool-failed",
        "no C compiler found (tried clang, cc, gcc; set CC to override)",
    )


def run_tool(command: tuple[str, ...], name: str, loc: Loc) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise UserError(loc, "tool-failed", f"cannot run {name}: {error}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise UserError(loc, "tool-failed", f"{name} failed:\n{detail}")


def default_loc(path: Path, loc: Loc | None) -> Loc:
    if loc is not None:
        return loc
    zero = Cursor(0, 0, 0)
    return Loc(File(path, ""), Span(zero, zero))


#
# Browser shell
#


PAGE = textwrap.dedent(
    """\
    <!doctype html>
    <meta charset="utf-8">
    <title>{title}</title>
    <pre id="output"></pre>
    <script>
    var Module = {{
      voluteWrite: function(text) {{
        document.getElementById("output").append(text);
      }},
    }};
    </script>
    <script src="{script}"></script>
    """
)
