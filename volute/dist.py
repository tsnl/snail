"""Write browser/Node bundles and execute them."""

import html
import json
import os
import re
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

__all__ = ["FEATURES", "Bundle", "build", "ensure_node_modules", "execute"]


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

    The entry is `main.mjs` (plus `package.json` and `build-sea.mjs`) for NodeJS
    and `<output>.html` for the browser. When `opt_level` is not `"0"`, optimizes
    `<output>.wasm` in place with `wasm-opt`.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    wasm_path = output.with_suffix(".wasm")
    wasm_path.write_bytes(binary)
    if opt_level != "0":
        optimize(wasm_path, opt_level, loc)
    runtime_dir = Path(__file__).with_name("runtime")
    for stem in ("volute_runtime", f"volute_runtime_{target}"):
        for ext in (".js", ".d.ts"):
            name = stem + ext
            shutil.copyfile(runtime_dir / name, output.with_name(name))
    start = START.format(target=target, wasm=json.dumps("./" + wasm_path.name))
    if target == "nodejs":
        entry = output.with_name("main.mjs")
        entry.write_text(start, encoding="utf-8")
        package = {
            "name": package_name(output.name),
            "private": True,
            "type": "module",
            "scripts": {
                "start": "node main.mjs",
                "sea": "node build-sea.mjs",
            },
            "dependencies": {
                "webgpu": WEBGPU_VERSION,
            },
        }
        output.with_name("package.json").write_text(
            json.dumps(package, indent=2) + "\n", encoding="utf-8"
        )
        output.with_name("build-sea.mjs").write_text(
            BUILD_SEA.format(
                wasm=json.dumps(wasm_path.name),
                binary=json.dumps(output.stem),
            ),
            encoding="utf-8",
        )
    else:
        entry = output.with_suffix(".html")
        entry.write_text(
            PAGE.format(title=html.escape(output.name), start=start), encoding="utf-8"
        )
    return Bundle(wasm_path, entry)


def ensure_node_modules(directory: Path, loc: Loc | None = None) -> None:
    """Ensure `node_modules` is present next to a NodeJS bundle's `package.json`."""
    target = directory / "node_modules"
    if target.exists() or target.is_symlink():
        return
    shared = shared_node_modules()
    if shared is not None:
        target.symlink_to(shared, target_is_directory=True)
        return
    zero = Cursor(0, 0, 0)
    error_loc = loc or Loc(File(directory / "package.json", ""), Span(zero, zero))
    try:
        result = subprocess.run(
            ("npm", "install", "--no-audit", "--no-fund"),
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise UserError(error_loc, "tool-failed", f"cannot run npm: {error}") from error
    if result.returncode:
        raise UserError(
            error_loc,
            "tool-failed",
            f"npm install failed:\n{result.stderr.strip() or result.stdout.strip()}",
        )


def execute(bundle: Bundle, loc: Loc) -> int:
    if bundle.entry.suffix == ".mjs":
        ensure_node_modules(bundle.entry.parent, loc)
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
# Tool invocation and package helpers
#


# Every Wasm feature Node and browsers run: not custom descriptors, whose exact
# references they reject, nor the compact import section they cannot read.
FEATURES = (
    "--all-features",
    "--disable-custom-descriptors",
    "--disable-compact-imports",
)

WEBGPU_VERSION = "^0.6.2"


def package_name(stem: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-.")
    return cleaned or "volute-program"


def shared_node_modules() -> Path | None:
    env_path = os.environ.get("VOLUTE_NODE_MODULES")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_dir():
            return candidate.resolve()
    repo_runtime = Path(__file__).resolve().parents[1] / "runtime" / "node_modules"
    if (repo_runtime / "webgpu").is_dir():
        return repo_runtime
    return None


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
# Entry points and Node 26 SEA builder
#


START = textwrap.dedent(
    """\
    import {{ instantiate, reportLeaks, runProgram }} from "./volute_runtime_{target}.js";

    const exports = await instantiate(new URL({wasm}, import.meta.url));
    await runProgram(exports);
    reportLeaks(exports);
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

BUILD_SEA = textwrap.dedent(
    """\
    import {{ execFileSync }} from "node:child_process";
    import {{ readFile, rm, writeFile }} from "node:fs/promises";
    import {{ createRequire }} from "node:module";
    import {{ dirname, join }} from "node:path";
    import {{ fileURLToPath }} from "node:url";

    const dir = dirname(fileURLToPath(import.meta.url));
    const require = createRequire(import.meta.url);
    const webgpuDir = dirname(require.resolve("webgpu/package.json"));
    const arch = process.platform === "darwin" ? "universal" : process.arch;
    const dawnNode = join(webgpuDir, "dist", `${{process.platform}}-${{arch}}`, "dawn.node");

    const runtimeSrc = (await readFile(join(dir, "volute_runtime.js"), "utf8"))
        .replace(/^export /gm, "");
    const nodejsSrc = (await readFile(join(dir, "volute_runtime_nodejs.js"), "utf8"))
        .replace(
            /^import\\s*\\{{([^;]*?)\\}}\\s*from\\s*"\\.\\/volute_runtime\\.js";\\s*/m,
            (_, names) => `const {{${{names.replace(/\\bas\\b/g, ":")}}}} = __voluteRuntime;\\n`,
        )
        .replace(/^export\\s*\\{{[^}}]*\\}};\\s*/gm, "")
        .replace(/^export /gm, "");
    const mainSrc = (await readFile(join(dir, "main.mjs"), "utf8"))
        .replace(/^import\\s*\\{{[^;]*?\\}}\\s*from\\s*"\\.\\/volute_runtime_nodejs\\.js";\\s*/m, "");

    const imports = [];
    const nodejsBody = nodejsSrc.replace(/^import\\s+.*?;\\s*$/gm, (line) => {{
        imports.push(line.trim());
        return "";
    }});

    const bundled = [
        ...imports,
        "const __voluteRuntime = (() => {{",
        runtimeSrc,
        "return {{ instantiate, runProgram, createRuntimeHost, reportLeaks, bindMethod }};",
        "}})();",
        nodejsBody,
        mainSrc,
    ].join("\\n");

    const entryPath = join(dir, "_sea_entry.mjs");
    const configPath = join(dir, "sea-config.json");
    const outputName = process.platform === "win32" ? {binary} + ".exe" : {binary};

    await writeFile(entryPath, bundled, "utf8");
    await writeFile(
        configPath,
        JSON.stringify(
            {{
                main: entryPath,
                mainFormat: "module",
                output: join(dir, outputName),
                disableExperimentalSEAWarning: true,
                assets: {{
                    "program.wasm": join(dir, {wasm}),
                    "dawn.node": dawnNode,
                }},
            }},
            null,
            2,
        ) + "\\n",
        "utf8",
    );

    try {{
        execFileSync(process.execPath, ["--build-sea", configPath], {{ stdio: "inherit" }});
    }} finally {{
        await rm(entryPath, {{ force: true }});
        await rm(configPath, {{ force: true }});
    }}
    """
)
