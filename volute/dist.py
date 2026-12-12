"""Emit LLVM IR, C FFI wrappers, and `build.ninja`, and build or run native targets."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import ninja as ninja_pkg

from . import llvm, mir, vocab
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
    """Write `<output>.ll`, `<output>_ffi.c`, `<output>.h`, and `build.ninja`, then invoke Ninja."""
    output.parent.mkdir(parents=True, exist_ok=True)
    ll_path = output.with_name(f"{output.name}.ll")
    ffi_path = output.with_name(f"{output.name}_ffi.c")
    h_path = output.with_name(f"{output.name}.h")
    ninja_path = output.parent / "build.ninja"
    error_loc = default_loc(ll_path, loc)
    try:
        unit = llvm.emit(program)
    except ValueError as error:
        raise UserError(error_loc, "extern-signature", str(error)) from error
    write_if_changed(ll_path, unit.ir)
    write_if_changed(ffi_path, unit.ffi)
    write_if_changed(h_path, unit.header)
    ninja_text, entry = render_ninja(
        ll_path, ffi_path, output, program.config, opt_level, cc, error_loc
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
    ll_path: Path,
    ffi_path: Path,
    output: Path,
    config: vocab.BuildConfig,
    opt_level: vocab.OptLevel,
    cc: str | None,
    loc: Loc,
) -> tuple[str, Path]:
    rt = runtime_dir().resolve()
    compiler = resolve_clang(cc, loc)
    target_flag = f"--target={config.triple}"
    lto = [f"-O{opt_level}", "-flto"] if opt_level != "0" else []
    llflags = [target_flag, "-Wno-override-module", f"-O{opt_level}", *lto[1:]]
    cflags = [
        target_flag,
        "-std=c11",
        "-fexceptions",
        f"-O{opt_level}",
        *lto[1:],
        f"-I{rt}",
    ]
    asmflags = [target_flag]
    ldflags = [target_flag, *lto, "-lm"]
    entry = (
        output.with_name(f"{output.name}{config.exe_suffix}")
        if config.exe_suffix
        else output
    )
    target_name = escape_ninja_path(entry.name)

    sources: tuple[tuple[str, str, str], ...] = (
        ("ll", ll_path.stem, ll_path.name),
        ("cc", ffi_path.stem, ffi_path.name),
        ("cc", "volute_runtime", str(rt / "volute_runtime.c")),
        ("cc", "volute_fiber", str(rt / "volute_fiber.c")),
        ("asm", "fcontext", str(rt / fcontext_filename(config))),
    )

    lines = [
        f"cc = {escape_ninja_var(shlex.quote(compiler))}",
        f"llflags = {escape_ninja_var(shlex.join(llflags))}",
        f"cflags = {escape_ninja_var(shlex.join(cflags))}",
        f"asmflags = {escape_ninja_var(shlex.join(asmflags))}",
        f"ldflags = {escape_ninja_var(shlex.join(ldflags))}",
        "",
        "rule ll",
        "  command = $cc $llflags -c $in -o $out",
        "",
        "rule cc",
        "  command = $cc $cflags -MMD -MF $out.d -c $in -o $out",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule asm",
        "  command = $cc $asmflags -c $in -o $out",
        "",
        "rule link",
        "  command = $cc $in $ldflags -o $out",
        "",
    ]
    objects: list[str] = []
    for index, (rule, stem, src_path) in enumerate(sources):
        obj = escape_ninja_path(f"obj/{index}_{stem}.o")
        objects.append(obj)
        lines.append(f"build {obj}: {rule} {escape_ninja_path(src_path)}")
    lines.append(f"build {target_name}: link {' '.join(objects)}")
    lines.append("")
    lines.append(f"default {target_name}")
    lines.append("")
    return "\n".join(lines), entry


def fcontext_filename(config: vocab.BuildConfig) -> str:
    match config.os, config.arch:
        case (("linux" | "macos"), "x86_64"):
            return "fcontext_x86_64_sysv.S"
        case "windows", "x86_64":
            return "fcontext_x86_64_win.S"
        case (("linux" | "macos"), "aarch64"):
            return "fcontext_aarch64_aapcs.S"
        case "windows", "aarch64":
            return "fcontext_aarch64_win.S"


def escape_ninja_path(text: str) -> str:
    return text.replace("$", "$$").replace(" ", "$ ").replace(":", "$:")


def escape_ninja_var(text: str) -> str:
    return text.replace("$", "$$")


def write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def resolve_clang(cc: str | None, loc: Loc) -> str:
    compiler = cc if cc is not None else os.environ.get("CC") or shutil.which("clang")
    if compiler is None:
        raise UserError(
            loc,
            "tool-failed",
            "clang is required to compile LLVM IR (install clang or pass --cc)",
        )
    if "clang" not in Path(compiler).name.lower():
        raise UserError(
            loc,
            "tool-failed",
            f"compiling LLVM IR requires clang (got {compiler!r})",
        )
    return compiler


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
