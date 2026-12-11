import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from volute import cli, dist, mir, parser, tir, vocab

__all__ = ["TensorTests"]

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
WGPU_ROOT = REPO_ROOT / "build" / "wgpu-native"
CC = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
HAS_TOOLS = CC is not None and shutil.which("ninja") is not None
HAS_WGPU = (
    HAS_TOOLS
    and (WGPU_ROOT / "include" / "webgpu" / "webgpu.h").is_file()
    and (WGPU_ROOT / "lib" / "libwgpu_native.so").is_file()
)


#
# Tensor library tests
#


@unittest.skipUnless(HAS_TOOLS, "C compiler and ninja required")
class TensorTests(unittest.TestCase):
    def test_cpu_ops_views_broadcast_and_batched_matmul(self) -> None:
        output = run_volute(
            textwrap.dedent(
                """
            import {
              prelude.heap { Heap }
              tensor { Tensor, TensorContext }
              tensor.cpu { Cpu, CpuTensor }
            }

            struct Main
              def main() =
                var cpu = Cpu {};
                var s23: [2]USize = [2, 3];
                var s3: [1]USize = [3];
                var da: [6]Float32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                var db: [3]Float32 = [10.0, 20.0, 30.0];
                var a = cpu.from_span(da.span(), s23.span());
                var b = cpu.from_span(db.span(), s3.span());

                var sum_ab = a + b;
                var d_exp: [6]Float32 = [11.0, 22.0, 33.0, 14.0, 25.0, 36.0];
                Check::expect(sum_ab.allclose(cpu.from_span(d_exp.span(), s23.span()), 0.0001));

                # Zero-copy transpose + reshape on non-contiguous view.
                var at = a.t();
                var s32: [2]USize = [3, 2];
                var d_at: [6]Float32 = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
                Check::expect(at.allclose(cpu.from_span(d_at.span(), s32.span()), 0.0001));
                var s6: [1]USize = [6];
                Check::expect(at.reshape(s6.span()).allclose(cpu.from_span(d_at.span(), s6.span()), 0.0001));

                # Reductions and softmax.
                var row_sum = a.sum(1);
                var d_rs: [2]Float32 = [6.0, 15.0];
                var s2: [1]USize = [2];
                Check::expect(row_sum.allclose(cpu.from_span(d_rs.span(), s2.span()), 0.0001));
                var row_max = a.max(1);
                var d_rm: [2]Float32 = [3.0, 6.0];
                Check::expect(row_max.allclose(cpu.from_span(d_rm.span(), s2.span()), 0.0001));
                var probs = a.softmax(1);
                var ones2 = cpu.ones(s2.span());
                Check::expect(probs.sum(1).allclose(ones2, 0.0001));

                # Batched matmul: [2, 2, 3] @ [1, 3, 2] -> [2, 2, 2].
                var sa3: [3]USize = [2, 2, 3];
                var sb3: [3]USize = [1, 3, 2];
                var d_ba: [12]Float32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0];
                var d_bb: [6]Float32 = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
                var mm = cpu.from_span(d_ba.span(), sa3.span()).matmul(cpu.from_span(d_bb.span(), sb3.span()));
                var sm3: [3]USize = [2, 2, 2];
                var d_mm: [8]Float32 = [4.0, 5.0, 10.0, 11.0, 3.0, 1.0, 2.0, 3.0];
                Check::expect(mm.allclose(cpu.from_span(d_mm.span(), sm3.span()), 0.0001));
                Print::print("ok\\n")

            struct Check
              def expect(cond: Bool) noa = if cond then () else Heap::trap()

            struct Print
              extern def print(text: Text) noa from "volute_runtime__print_utf8"
            """
            ).lstrip()
        )
        self.assertEqual(output, "ok\n")

    def test_symbolic_grad_and_second_derivative(self) -> None:
        output = run_volute(
            textwrap.dedent(
                """
            import {
              prelude.heap { Heap }
              tensor { Tensor, TensorContext }
              tensor.cpu { Cpu, CpuTensor }
              tensor.sym { Tracer, Sym }
            }

            struct Main
              def main() =
                var cpu = Cpu {};
                var tr = Tracer::new();
                var s3: [1]USize = [3];
                var sx = tr.input("x", s3.span());
                # f(x) = sum(x^3) -> f'(x) = 3 x^2, f''(x) = 6 x.
                var f = (sx * sx * sx).sum_all();
                var df = tr.grad(f, sx);
                var d2f = tr.grad(df.sum_all(), sx);

                var dx: [3]Float32 = [-2.0, 0.5, 3.0];
                var cx = cpu.from_span(dx.span(), s3.span());
                var outs: [3]Sym = [f, df, d2f];
                var ins: [1]CpuTensor = [cx];
                var res = tr.eval(cpu, outs.span(), ins.span());

                var exp_df: [3]Float32 = [12.0, 0.75, 27.0];
                var exp_d2f: [3]Float32 = [-12.0, 3.0, 18.0];
                Check::expect(res[1].allclose(cpu.from_span(exp_df.span(), s3.span()), 0.0001));
                Check::expect(res[2].allclose(cpu.from_span(exp_d2f.span(), s3.span()), 0.0001));

                # Tied max_keepdim gradient splits 0.5 / 0.5.
                var tr2 = Tracer::new();
                var s4: [1]USize = [4];
                var sm = tr2.input("m", s4.span());
                var mx = sm.max_keepdim(0).sum_all();
                var dmx = tr2.grad(mx, sm);
                var dm: [4]Float32 = [1.0, 5.0, 5.0, 2.0];
                var in2: [1]CpuTensor = [cpu.from_span(dm.span(), s4.span())];
                var got_dmx = tr2.eval_one(cpu, dmx, in2.span());
                var exp_dmx: [4]Float32 = [0.0, 0.5, 0.5, 0.0];
                Check::expect(got_dmx.allclose(cpu.from_span(exp_dmx.span(), s4.span()), 0.0001));

                # Unary math + relu + broadcast grad checked against finite diffs.
                var tr3 = Tracer::new();
                var sa = tr3.input("a", s3.span());
                var l = (sa.exp().log() + sa.sqrt() + sa.relu() + sa.sigmoid()).sum_all();
                var dla = tr3.grad(l, sa);
                var da: [3]Float32 = [0.5, 1.5, 2.5];
                var ca = cpu.from_span(da.span(), s3.span());
                var in3: [1]CpuTensor = [ca];
                var got_dla = tr3.eval_one(cpu, dla, in3.span());
                var fd = Check::fd_unary(cpu, ca, 0.001);
                Check::expect(got_dla.allclose(fd, 0.002));
                Check::expect(tr.display().len() > 0);
                Print::print("ok\\n")

            struct Check
              def expect(cond: Bool) noa = if cond then () else Heap::trap()

              def eval_unary<T: Tensor>(a: T) -> T =
                (a.exp().log() + a.sqrt() + a.relu() + a.sigmoid()).sum_all()

              def fd_unary(cpu: Cpu, a: CpuTensor, eps: Float32) -> CpuTensor =
                var base = a.to_span();
                var n = base.len();
                var grad = Span::alloc<Float32>(n, 0.0);
                var i: USize = 0;
                while i < n do
                ( var orig = base[i];
                  base[i] = orig + eps;
                  var lp = Check::eval_unary(cpu.from_span(base, a.shape())).item();
                  base[i] = orig - eps;
                  var lm = Check::eval_unary(cpu.from_span(base, a.shape())).item();
                  base[i] = orig;
                  grad[i] = (lp - lm) / (2.0 * eps);
                  i = i + 1 );
                cpu.from_span(grad, a.shape())

            struct Print
              extern def print(text: Text) noa from "volute_runtime__print_utf8"
            """
            ).lstrip()
        )
        self.assertEqual(output, "ok\n")

    def test_cli_extra_cflags_and_ldflags(self) -> None:
        args_parser = cli.build_arg_parser()
        parsed_args = args_parser.parse_args(
            [
                "build",
                "app/tensor_demo.volute",
                "--cflag=-I/tmp/inc",
                "--ldflag=-L/tmp/lib",
                "--ldflag=-lwgpu_native",
            ]
        )
        compile_args = cli.CompileArgs.from_argparse_namespace(parsed_args)
        self.assertEqual(compile_args.extra_cflags, ("-I/tmp/inc",))
        self.assertEqual(compile_args.extra_ldflags, ("-L/tmp/lib", "-lwgpu_native"))
        with tempfile.TemporaryDirectory() as directory:
            entry_path = Path(directory) / "main.volute"
            entry_path.write_text("struct Main def main() = ()", encoding="utf-8")
            parsed = parser.Parser().parse_program(entry_path, SRC_ROOT)
            program = mir.lower(
                tir.elaborate(parsed, "Main", vocab.build_config("native"))
            )
            out = Path(directory) / "Main"
            bundle = dist.build(
                program,
                out,
                "native",
                emit_only=True,
                extra_cflags=compile_args.extra_cflags,
                extra_ldflags=compile_args.extra_ldflags,
            )
            ninja = bundle.ninja_file.read_text(encoding="utf-8")
            self.assertIn("-I/tmp/inc", ninja)
            self.assertIn("-L/tmp/lib", ninja)
            self.assertIn("-lwgpu_native", ninja)

    @unittest.skipUnless(
        HAS_WGPU, "wgpu-native library not installed in build/wgpu-native"
    )
    def test_wgpu_demo_end_to_end(self) -> None:
        demo = REPO_ROOT / "app" / "tensor_demo.volute"
        output = run_volute_file(
            demo,
            extra_sources=(SRC_ROOT / "tensor" / "wgpu_native.c",),
            extra_cflags=(f"-I{WGPU_ROOT / 'include'}",),
            extra_ldflags=(
                f"-L{WGPU_ROOT / 'lib'}",
                "-lwgpu_native",
                f"-Wl,-rpath,{WGPU_ROOT / 'lib'}",
            ),
        )
        self.assertIn("wgpu-native ready", output)
        self.assertIn("after 1 GPU SGD step:", output)


#
# Helpers
#


def run_volute(source_text: str) -> str:
    with tempfile.TemporaryDirectory() as directory:
        entry_path = Path(directory) / "test_main.volute"
        entry_path.write_text(source_text, encoding="utf-8")
        return run_volute_file(entry_path)


def run_volute_file(
    entry_path: Path,
    *,
    extra_sources: tuple[Path, ...] = (),
    extra_cflags: tuple[str, ...] = (),
    extra_ldflags: tuple[str, ...] = (),
) -> str:
    parsed = parser.Parser().parse_program(entry_path, SRC_ROOT)
    config = vocab.build_config("native")
    checked = tir.elaborate(parsed, "Main", config)
    lowered = mir.lower(checked)
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "Main"
        bundle = dist.build(
            lowered,
            out,
            "native",
            opt_level="1",
            extra_sources=extra_sources,
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
        )
        proc = subprocess.run(
            (str(bundle.entry.resolve()),),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or proc.stderr:
            raise AssertionError(
                f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc.stdout
