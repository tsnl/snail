import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from volute import c_dist

__all__ = ["CBackendTests"]


@unittest.skipUnless(shutil.which("clang"), "requires Clang")
class CBackendTests(unittest.TestCase):
    def test_hosts_layout_ownership_and_foreign_handles(self) -> None:
        program = textwrap.dedent("""\
            import { prelude.heap { Mem } }
            struct extern Handle
            struct Host
              extern def make(n: UInt32) -> Handle from "make_handle"
              extern def maybe(b: Bool) -> Option<Handle> from "maybe_handle"
              extern def value(h: Handle) -> UInt32 from "read_handle"
              extern def optional(h: Option<Handle>) -> UInt32 from "read_handle"
              extern def releases() noa -> UInt32 from "release_count"
              extern def unused() from "unavailable"
              extern def print(text: Text) from "volute_runtime__print_utf8"
            struct Counter { n: UInt32 }
              def add(*self, n: UInt32) noa = self.n <- self.n + n
            struct Main
              def host() -> Text cfg(host = browser) = "web"
              def host() -> Text cfg(host = native) = "native"
              def sum() -> UInt32 =
                var h = Host::make(7);
                var refs = Span::alloc(2, h);
                var p = &refs[1];
                var weak = p.downgrade();
                var counter = Counter { n = Host::optional(Host::maybe(false)) };
                counter.add(Host::value(refs[0]));
                counter.add(Host::optional(Host::maybe(true)));
                match weak.upgrade() with
                  | Option::Some { value } -> counter.n + Host::value(*value)
                  | Option::None -> 0
              def main() =
                var n = Main::sum();
                Host::print("✓ ");
                Host::print(fmt("{} {} {} {}\\n", Main::host(), Mem::size_of<USize>(), n, Host::releases()))
            """)
        adapter = textwrap.dedent("""\
            #include "Main.h"
            #include <stdlib.h>
            static uint32_t releases;
            static void release(void *p) { ++releases; free(p); }
            VoluteHostRef make_handle(uint32_t n) {
                uint32_t *p = malloc(sizeof *p);
                *p = n;
                return (VoluteHostRef){p, release};
            }
            VoluteHostRef maybe_handle(uint32_t present) {
                return present ? make_handle(5) : (VoluteHostRef){0};
            }
            uint32_t read_handle(void *p) { return p ? *(uint32_t *)p : 0; }
            uint32_t release_count(void) { return releases; }
            """)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.volute").write_text(program)
            glue = root / "host.c"
            glue.write_text(adapter)
            native = cli(root, "run", "--target", "native", "--link", str(glue))
            self.assertEqual((native.stdout, native.stderr), ("✓ native 8 19 2\n", ""))
            if shutil.which("emcc") and shutil.which("node"):
                built = cli(
                    root,
                    "build",
                    "--backend",
                    "c",
                    "--target",
                    "browser",
                    "--link",
                    str(glue),
                )
                page = root / built.stdout.strip()
                self.assertTrue(page.is_file())
                self.assertTrue(page.with_suffix(".wasm").is_file())
                web = subprocess.run(
                    ["node", str(page.with_suffix(".js"))],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual((web.stdout, web.stderr), ("✓ web 4 19 2\n", ""))

    def test_library_is_linkable_and_keeps_bit_exact_numeric_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.volute").write_text(
                textwrap.dedent("""\
                struct Host
                  extern def arg() noa -> Int64 from "argument"
                struct Main
                  def main() -> UInt64 =
                    var n = Host::arg();
                    var a: Int8 = Int8(n);
                    var b: UInt64 = UInt64(Float64(1e100));
                    var c: Int32 = Int32(Float64(-1e100));
                    var r: Int64 = -9223372036854775808 % n;
                    var s: Int8 = a << 9;
                    var d: Int8 = s >> 1;
                    b + UInt64(c) + UInt64(r) + UInt64(d) + UInt64(s)
                """)
            )
            built = cli(root, "build", "--backend", "c", "--library", "-O2")
            archive = root / built.stdout.strip()
            self.assertTrue(archive.with_suffix(".c").is_file())
            host = root / "main.c"
            host.write_text(
                textwrap.dedent("""\
                #include "Main.h"
                uint64_t argument(void) { return UINT64_MAX; }
                int main(void) {
                    return volute_main() != UINT64_MAX - UINT64_C(2147483651) || volute_report_leaks();
                }
                """)
            )
            executable = root / "test"
            subprocess.run(
                [
                    "clang",
                    "-std=c11",
                    "-I",
                    str(archive.parent),
                    str(host),
                    str(archive),
                    "-lm",
                    "-o",
                    str(executable),
                ],
                check=True,
            )
            subprocess.run([str(executable)], check=True)

    def test_bounds_and_division_trap_at_runtime(self) -> None:
        for body in (
            "var index: USize = 3; [1, 2][index]",
            "var n: Int8 = -128; Int32(n / -1)",
            "var n: Int32 = 0; 1 / n",
        ):
            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "main.volute").write_text(
                    f"struct Main def main() -> Int32 = {body}"
                )
                built = cli(root, "build", "--backend", "c", "-O2")
                ran = subprocess.run(
                    [str(root / built.stdout.strip())], cwd=root, capture_output=True
                )
                self.assertNotEqual(ran.returncode, 0)

    def test_host_owns_an_aggregate_result_until_it_drops_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.volute").write_text("struct Main def main() -> &Int32 = &42")
            built = cli(root, "build", "--backend", "c", "--library")
            archive = root / built.stdout.strip()
            host = root / "host.c"
            host.write_text(
                textwrap.dedent("""\
                #include "Main.h"
                #include "Main.h"
                #include <string.h>
                int main(void) {
                    volute_main_result result;
                    volute_main((uintptr_t)&result);
                    uintptr_t ptr;
                    uint32_t value;
                    memcpy(&ptr, result.bytes, sizeof ptr);
                    memcpy(&value, (const void *)ptr, sizeof value);
                    volute_main_drop_result(&result);
                    return value != 42 || volute_report_leaks() != 0;
                }
                """)
            )
            exe = root / "test"
            subprocess.run(
                [
                    "clang",
                    "-std=c11",
                    "-I",
                    str(archive.parent),
                    str(host),
                    str(archive),
                    "-lm",
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_incompatible_native_arch_is_diagnosed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = cli(
                Path(tmp),
                "build",
                "--target",
                "native",
                "--arch",
                "wasm32",
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(c_dist.native_arch(), result.stderr)


def cli(
    root: Path, command: str, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "volute.cli",
            command,
            str(root / "main.volute"),
            "Main",
            *args,
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise AssertionError(result.stderr)
    return result
