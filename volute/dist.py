"""Emit C11 sources and a `build.ninja` file, and build or run native/browser targets."""

import html
import os
import shlex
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
    ninja_file: Path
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
    extra_cflags: tuple[str, ...] = (),
    extra_ldflags: tuple[str, ...] = (),
    cc: str | None = None,
) -> Bundle:
    """Write `<output>.c`, `<output>.h`, and `build.ninja`, then invoke Ninja."""
    output.parent.mkdir(parents=True, exist_ok=True)
    c_path = output.with_suffix(".c")
    h_path = output.with_suffix(".h")
    ninja_path = output.parent / "build.ninja"
    error_loc = default_loc(c_path, loc)
    try:
        unit = c.emit(program)
    except ValueError as error:
        raise UserError(error_loc, "extern-signature", str(error)) from error
    write_if_changed(c_path, unit.source)
    write_if_changed(h_path, unit.header)
    ninja_text, entry = render_ninja(
        c_path,
        output,
        target,
        program.arch,
        opt_level,
        extra_sources,
        extra_cflags,
        extra_ldflags,
        cc,
        error_loc,
        require_compiler=not emit_only,
    )
    write_if_changed(ninja_path, ninja_text)
    if target == "browser":
        write_if_changed(
            entry,
            PAGE.format(
                title=html.escape(output.name),
                script=html.escape(output.with_suffix(".js").name),
            ),
        )
    if emit_only:
        return Bundle(c_path, h_path, ninja_path, c_path)
    ninja = os.environ.get("NINJA") or "ninja"
    run_tool((ninja, "-C", str(output.parent)), ninja, error_loc)
    return Bundle(c_path, h_path, ninja_path, entry)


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
# Ninja build file generation
#


def render_ninja(
    c_path: Path,
    output: Path,
    target: vocab.Target,
    arch: vocab.Arch,
    opt_level: vocab.OptLevel,
    extra_sources: tuple[Path, ...],
    extra_cflags: tuple[str, ...],
    extra_ldflags: tuple[str, ...],
    cc: str | None,
    loc: Loc,
    *,
    require_compiler: bool,
) -> tuple[str, Path]:
    rt = runtime_dir().resolve()
    if target == "native":
        compiler = resolve_c_compiler(cc, loc, required=require_compiler)
        runtime_unit = rt / "volute_runtime_native.c"
        cflags = ["-std=c11", f"-O{opt_level}", f"-I{rt}", *extra_cflags]
        ldflags = ["-lm", *extra_ldflags]
        entry = output.with_suffix(".exe") if os.name == "nt" else output
        link_outputs = escape_ninja_path(entry.name)
        default_target = escape_ninja_path(entry.name)
    else:
        compiler = cc or os.environ.get("EMCC") or "emcc"
        runtime_unit = rt / "volute_runtime_browser.c"
        cflags = ["-std=c11", f"-O{opt_level}", f"-I{rt}", *extra_cflags]
        ldflags = [
            f"-O{opt_level}",
            "-sJSPI=1",
            "-sALLOW_MEMORY_GROWTH=1",
            *extra_ldflags,
        ]
        if arch == "wasm64":
            cflags.append("-sMEMORY64=1")
            ldflags.append("-sMEMORY64=1")
        js_name = escape_ninja_path(output.with_suffix(".js").name)
        wasm_name = escape_ninja_path(output.with_suffix(".wasm").name)
        entry = output.with_suffix(".html")
        link_outputs = f"{js_name} | {wasm_name}"
        default_target = js_name

    sources: tuple[tuple[str, str], ...] = (
        (c_path.stem, c_path.name),
        ("volute_runtime_core", str(rt / "volute_runtime_core.c")),
        (runtime_unit.stem, str(runtime_unit)),
        ("volute_main", str(rt / "volute_main.c")),
        *((src.stem, str(src.resolve())) for src in extra_sources),
    )

    lines = [
        f"cc = {escape_ninja_var(shlex.quote(compiler))}",
        f"cflags = {escape_ninja_var(shlex.join(cflags))}",
        f"ldflags = {escape_ninja_var(shlex.join(ldflags))}",
        "",
        "rule cc",
        "  command = $cc $cflags -MMD -MF $out.d -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule link",
        "  command = $cc $in $ldflags -o $out",
        "",
    ]
    objects: list[str] = []
    for index, (stem, src_path) in enumerate(sources):
        obj = escape_ninja_path(f"obj/{index}_{stem}.o")
        objects.append(obj)
        lines.append(f"build {obj}: cc {escape_ninja_path(src_path)}")
    lines.append(f"build {link_outputs}: link {' '.join(objects)}")
    lines.append("")
    lines.append(f"default {default_target}")
    lines.append("")
    return "\n".join(lines), entry


def escape_ninja_path(text: str) -> str:
    return text.replace("$", "$$").replace(" ", "$ ").replace(":", "$:")


def escape_ninja_var(text: str) -> str:
    return text.replace("$", "$$")


def write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def resolve_c_compiler(cc: str | None, loc: Loc, *, required: bool) -> str:
    if cc is not None:
        return cc
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    for candidate in ("clang", "cc", "gcc"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    if not required:
        return "cc"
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
