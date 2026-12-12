"""Emit C11 sources and a `build.ninja` file, and build or run native targets."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import ninja as ninja_pkg

from . import c, mir, vocab
from .excepts import UserError
from .source import Cursor, File, Loc, Span

__all__ = ["build", "execute", "resolve_ninja", "runtime_dir"]


#
# Public API
#


def runtime_dir() -> Path:
    return Path(__file__).with_name("runtime")


def resolve_ninja() -> str:
    env_ninja = os.environ.get("NINJA")
    if env_ninja:
        return env_ninja
    bundled = Path(ninja_pkg.BIN_DIR) / ("ninja.exe" if os.name == "nt" else "ninja")
    if bundled.is_file():
        return str(bundled)
    return "ninja"


def build(
    program: mir.Program,
    output: Path,
    opt_level: vocab.OptLevel = "0",
    loc: Loc | None = None,
    *,
    cc: str | None = None,
) -> Path:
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
        c_path, output, program.config, opt_level, cc, error_loc
    )
    write_if_changed(ninja_path, ninja_text)
    ninja_bin = resolve_ninja()
    run_tool((ninja_bin, "-C", str(output.parent)), ninja_bin, error_loc)
    return entry


def execute(entry: Path, loc: Loc) -> int:
    try:
        return subprocess.run((str(entry.resolve()),), check=False).returncode
    except OSError as error:
        raise UserError(loc, "tool-failed", f"cannot run {entry}: {error}") from error
    except KeyboardInterrupt:
        return 130


#
# Ninja build file generation
#


def render_ninja(
    c_path: Path,
    output: Path,
    config: vocab.BuildConfig,
    opt_level: vocab.OptLevel,
    cc: str | None,
    loc: Loc,
) -> tuple[str, Path]:
    rt = runtime_dir().resolve()
    compiler = resolve_c_compiler(cc, loc)
    cflags = ["-std=c11", f"-O{opt_level}", f"-I{rt}"]
    ldflags = ["-lm"]
    if config.triple != vocab.DEFAULT_CONFIG.triple:
        if "clang" not in Path(compiler).name.lower():
            raise UserError(
                loc,
                "tool-failed",
                f"cross-compiling for --target={config.triple} requires clang (got {compiler!r})",
            )
        cflags.append(f"--target={config.triple}")
        ldflags.append(f"--target={config.triple}")
    entry = output.with_suffix(config.exe_suffix) if config.exe_suffix else output
    target_name = escape_ninja_path(entry.name)

    sources: tuple[tuple[str, str], ...] = (
        (c_path.stem, c_path.name),
        ("volute_runtime", str(rt / "volute_runtime.c")),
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
    lines.append(f"build {target_name}: link {' '.join(objects)}")
    lines.append("")
    lines.append(f"default {target_name}")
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
