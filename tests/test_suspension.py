import platform
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from volute import c, mir, parser, source, suspend, tir, vocab, wasm
from volute.excepts import UserError

__all__ = ["SuspensionTests"]

FIXTURES = Path(__file__).with_name("c")


class SuspensionTests(unittest.TestCase):
    def program(self, config: vocab.BuildConfig) -> mir.Program:
        parsed = parser.Parser(config=config).parse_program(FIXTURES / "frames.volute")
        return mir.lower(tir.elaborate(parsed, "Main"))

    def test_only_transitive_callers_suspend(self) -> None:
        program = self.program(vocab.BuildConfig("browser", "wasm32", "c"))
        suspended = suspend.plan(program)
        self.assertEqual(
            {name.rsplit(".", 1)[-1] for name in suspended}, {"main", "open", "read"}
        )
        self.assertTrue(any(f.name.endswith(".add") for f in program.functions))
        self.assertIn("void get_buffer_store(", c.header(program))

    def test_direct_wasm_only_requires_reachable_imports(self) -> None:
        p = parser.Parser()
        decl = 'struct Gpu extern def read() noa -> UInt32 from "callback:read"\n'
        decl += "struct Main\n  def main() noa -> UInt32 = "

        def compile_body(body: str) -> bytes:
            file = p.parse(source.File(Path("main.volute"), decl + body))
            return wasm.emit(
                mir.lower(tir.elaborate(p.program_from_file("main", file), "Main"))
            )

        self.assertTrue(compile_body("42").startswith(b"\0asm"))
        with self.assertRaises(UserError) as error:
            compile_body("Gpu::read()")
        self.assertEqual(error.exception.id, "extern-signature")
        self.assertTrue(error.exception.loc.as_link().startswith("main.volute:3:"))

    @unittest.skipUnless(shutil.which("clang"), "Clang is required")
    def test_native(self) -> None:
        arch = (
            "aarch64"
            if platform.machine().lower() in {"arm64", "aarch64"}
            else "x86_64"
        )
        self.exercise(vocab.BuildConfig("native", arch, "c"), "clang")

    @unittest.skipUnless(
        shutil.which("emcc") and shutil.which("node"),
        "Emscripten and Node are required",
    )
    def test_emscripten(self) -> None:
        self.exercise(vocab.BuildConfig("nodejs", "wasm32", "c"), "emcc")

    def exercise(self, config: vocab.BuildConfig, compiler: str) -> None:
        program = self.program(config)
        program = replace(
            program,
            functions=tuple(
                replace(fn, export="take_buffer") if fn.name.endswith(".open") else fn
                for fn in program.functions
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Main.c").write_text(c.emit(program))
            (root / "Main.h").write_text(c.header(program))
            exe = root / ("proof" if compiler == "clang" else "proof.cjs")
            cmd = [
                compiler,
                "-std=c11",
                "-O2",
                "-I.",
                "Main.c",
                str(FIXTURES / "frames.c"),
                "-lm",
                "-o",
                str(exe),
            ]
            subprocess.run(cmd, cwd=root, check=True)
            subprocess.run([exe] if compiler == "clang" else ["node", exe], check=True)
