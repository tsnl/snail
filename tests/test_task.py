import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

__all__ = ["TaskTests"]

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("-std=c11", "-Ivolute/rt", "volute/rt/task.c", "tests/c/task.c")


class TaskTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "a C11 compiler is required")
    def test_native(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "task"
            threads = (
                ["-pthread", "-DVOLUTE_TEST_THREADS"] if os.name == "posix" else []
            )
            subprocess.run(["cc", *SOURCES, *threads, "-o", exe], check=True, cwd=ROOT)
            subprocess.run([exe], check=True)

    @unittest.skipUnless(
        shutil.which("emcc") and shutil.which("node"),
        "Emscripten and Node are required",
    )
    def test_emscripten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "task.cjs"
            subprocess.run(
                ["emcc", *SOURCES, "-sENVIRONMENT=node", "-o", script],
                check=True,
                cwd=ROOT,
            )
            subprocess.run(["node", script], check=True)
