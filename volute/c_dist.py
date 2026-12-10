"""Compile a generated C translation unit for the native or Emscripten host."""

import html
import platform
import subprocess
from pathlib import Path

from . import c, dist, mir, vocab
from .excepts import UserError
from .source import Loc

__all__ = ["build", "execute", "native_arch"]


def build(
    program: mir.Program,
    output: Path,
    host: vocab.Target,
    level: vocab.OptLevel,
    loc: Loc,
    *,
    library: bool = False,
    link: tuple[Path, ...] = (),
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_suffix(".c")
    try:
        module = c.Emitter(program)
        source.write_text(module.source(), encoding="utf-8")
        output.with_suffix(".h").write_text(module.header(), encoding="utf-8")
    except ValueError as e:
        raise UserError(loc, "extern-signature", str(e)) from e
    native = host == "native"
    compiler = "clang" if native else "emcc"
    opts = ["-std=c11", "-ffp-contract=off", "-O" + ("3" if level == "4" else level)]
    if not native and program.arch == "wasm64":
        opts.append("-sMEMORY64=1")
    if library:
        obj, archive = output.with_suffix(".o"), output.with_suffix(".a")
        run_tool([compiler, *opts, "-c", str(source), "-o", str(obj)], loc)
        run_tool(["ar" if native else "emar", "rcs", str(archive), str(obj)], loc)
        return archive
    if any(plan.function.export == "main" for plan in module.plans.values()):
        opts.append("-DVOLUTE_MAIN_TASK")
        if native:
            opts.append("-pthread")
    entry = output if native else output.with_suffix(".js")
    if not native:
        opts.extend(["-sALLOW_MEMORY_GROWTH=1", "-sEXIT_RUNTIME=1"])
    run_tool(
        [
            compiler,
            *opts,
            "-I",
            str(output.parent),
            str(source),
            str(Path(__file__).with_name("c_main.c")),
            *(str(p.resolve()) for p in link),
            "-lm",
            "-o",
            str(entry),
        ],
        loc,
    )
    if host != "browser":
        return entry
    page = output.with_suffix(".html")
    page.write_text(
        BROWSER_PAGE.format(
            title=html.escape(output.name), script=html.escape(entry.name)
        ),
        encoding="utf-8",
    )
    return page


def execute(entry: Path, host: vocab.Target, loc: Loc) -> int:
    if host == "browser":
        return dist.execute(dist.Bundle(entry.with_suffix(".wasm"), entry), loc)
    command = [str(entry.resolve())]
    if host == "nodejs":
        command.insert(0, "node")
    return subprocess.run(command, check=False).returncode


def native_arch() -> vocab.Arch:
    match platform.machine().lower():
        case "amd64" | "x86_64":
            return "x86_64"
        case "arm64" | "aarch64":
            return "aarch64"
        case machine:
            raise ValueError(f"unsupported native architecture {machine!r}")


def run_tool(command: list[str], loc: Loc) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise UserError(
            loc, "tool-failed", f"cannot run {command[0]}: {error}"
        ) from error
    if result.returncode:
        raise UserError(
            loc,
            "tool-failed",
            f"{command[0]} failed:\n{result.stderr.strip() or result.stdout.strip()}",
        )


BROWSER_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>{title}</title>
<pre id="output"></pre>
<script>
const output = document.getElementById("output");
const write = text => output.append(document.createTextNode(text));
const line = text => write(text + "\\n");
var Module = {{ voluteWrite: write, print: line, printErr: line }};
</script>
<script src="{script}"></script>
"""
