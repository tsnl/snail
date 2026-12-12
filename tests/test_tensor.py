import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from volute import dist, llvm, mir, parser, perceus, tir, vocab

__all__ = ["TensorTests"]

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
WGPU_ROOT = REPO_ROOT / "build" / "wgpu-native"
CLANG = shutil.which("clang")
HAS_TOOLS = CLANG is not None
HAS_WGPU = (
    HAS_TOOLS
    and (WGPU_ROOT / "include" / "webgpu" / "webgpu.h").is_file()
    and (WGPU_ROOT / "lib" / "libwgpu_native.so").is_file()
)


#
# Tensor library tests
#


@unittest.skipUnless(HAS_TOOLS, "clang and ninja are required")
class TensorTests(unittest.TestCase):
    def test_cpu_ops_views_broadcast_and_batched_matmul(self) -> None:
        output = run_volute(
            textwrap.dedent(
                """
            import {
              tensor { Tensor, TensorContext }
              tensor.cpu { Cpu, CpuTensor }
            }

            struct Main
              def main() =
                let cpu = Cpu {} in
                let s23: [2]USize = [2, 3] in
                let s3: [1]USize = [3] in
                let da: [6]Float32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] in
                let db: [3]Float32 = [10.0, 20.0, 30.0] in
                let a = cpu.from_span(da.span(), s23.span()) in
                let b = cpu.from_span(db.span(), s3.span()) in

                let sum_ab = a + b in
                let d_exp: [6]Float32 = [11.0, 22.0, 33.0, 14.0, 25.0, 36.0] in
                Check::expect(sum_ab.allclose(cpu.from_span(d_exp.span(), s23.span()), 0.0001));

                # Zero-copy transpose + reshape on non-contiguous view.
                let at = a.t() in
                let s32: [2]USize = [3, 2] in
                let d_at: [6]Float32 = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0] in
                Check::expect(at.allclose(cpu.from_span(d_at.span(), s32.span()), 0.0001));
                let s6: [1]USize = [6] in
                Check::expect(at.reshape(s6.span()).allclose(cpu.from_span(d_at.span(), s6.span()), 0.0001));

                # Reductions and softmax.
                let row_sum = a.sum(1) in
                let d_rs: [2]Float32 = [6.0, 15.0] in
                let s2: [1]USize = [2] in
                Check::expect(row_sum.allclose(cpu.from_span(d_rs.span(), s2.span()), 0.0001));
                let row_max = a.max(1) in
                let d_rm: [2]Float32 = [3.0, 6.0] in
                Check::expect(row_max.allclose(cpu.from_span(d_rm.span(), s2.span()), 0.0001));
                let probs = a.softmax(1) in
                let ones2 = cpu.ones(s2.span()) in
                Check::expect(probs.sum(1).allclose(ones2, 0.0001));

                # Batched matmul: [2, 2, 3] @ [1, 3, 2] -> [2, 2, 2].
                let sa3: [3]USize = [2, 2, 3] in
                let sb3: [3]USize = [1, 3, 2] in
                let d_ba: [12]Float32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0] in
                let d_bb: [6]Float32 = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0] in
                let mm = cpu.from_span(d_ba.span(), sa3.span()).matmul(cpu.from_span(d_bb.span(), sb3.span())) in
                let sm3: [3]USize = [2, 2, 2] in
                let d_mm: [8]Float32 = [4.0, 5.0, 10.0, 11.0, 3.0, 1.0, 2.0, 3.0] in
                Check::expect(mm.allclose(cpu.from_span(d_mm.span(), sm3.span()), 0.0001));
                Print::print("ok\\n")

            struct Check
              def expect(cond: Bool) noa = if cond then () else Panic::trap()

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
              tensor { Tensor, TensorContext }
              tensor.cpu { Cpu, CpuTensor }
              tensor.sym { Tracer, Sym }
            }

            struct Main
              def main() =
                let cpu = Cpu {} in
                let tr = Tracer::new() in
                let s3: [1]USize = [3] in
                let sx = tr.input(0, "x", s3.span()) in
                # f(x) = sum(x^3) -> f'(x) = 3 x^2, f''(x) = 6 x.
                let f = (sx * sx * sx).sum_all() in
                let df = tr.grad(f, sx) in
                let d2f = tr.grad(df.sum_all(), sx) in

                let dx: [3]Float32 = [-2.0, 0.5, 3.0] in
                let cx = cpu.from_span(dx.span(), s3.span()) in
                let outs: [3]Sym = [f, df, d2f] in
                let ins: [1]CpuTensor = [cx] in
                let res = tr.eval(cpu, outs.span(), ins.span()) in

                let exp_df: [3]Float32 = [12.0, 0.75, 27.0] in
                let exp_d2f: [3]Float32 = [-12.0, 3.0, 18.0] in
                Check::expect(res[1].allclose(cpu.from_span(exp_df.span(), s3.span()), 0.0001));
                Check::expect(res[2].allclose(cpu.from_span(exp_d2f.span(), s3.span()), 0.0001));

                # Tied max_keepdim gradient splits 0.5 / 0.5.
                let tr2 = Tracer::new() in
                let s4: [1]USize = [4] in
                let sm = tr2.input(0, "m", s4.span()) in
                let mx = sm.max_keepdim(0).sum_all() in
                let dmx = tr2.grad(mx, sm) in
                let dm: [4]Float32 = [1.0, 5.0, 5.0, 2.0] in
                let in2: [1]CpuTensor = [cpu.from_span(dm.span(), s4.span())] in
                let got_dmx = tr2.eval_one(cpu, dmx, in2.span()) in
                let exp_dmx: [4]Float32 = [0.0, 0.5, 0.5, 0.0] in
                Check::expect(got_dmx.allclose(cpu.from_span(exp_dmx.span(), s4.span()), 0.0001));

                # Unary math + relu + broadcast grad checked against finite diffs.
                let tr3 = Tracer::new() in
                let sa = tr3.input(0, "a", s3.span()) in
                let l = (sa.exp().log() + sa.sqrt() + sa.relu() + sa.sigmoid()).sum_all() in
                let dla = tr3.grad(l, sa) in
                let da: [3]Float32 = [0.5, 1.5, 2.5] in
                let ca = cpu.from_span(da.span(), s3.span()) in
                let in3: [1]CpuTensor = [ca] in
                let got_dla = tr3.eval_one(cpu, dla, in3.span()) in
                let fd = Check::fd_unary(cpu, ca, 0.001) in
                Check::expect(got_dla.allclose(fd, 0.002));
                Check::expect(f.display().len() > 0);
                Print::print("ok\\n")

            struct Check
              def expect(cond: Bool) noa = if cond then () else Panic::trap()

              def eval_unary<T: Tensor>(a: T) -> T =
                (a.exp().log() + a.sqrt() + a.relu() + a.sigmoid()).sum_all()

              def fd_unary(cpu: Cpu, a: CpuTensor, eps: Float32) -> CpuTensor =
                let base = a.to_span() in
                let grad = Check::fd_loop(cpu, a.shape(), base, eps, Span::alloc<Float32>(base.len(), 0.0), 0) in
                cpu.from_span(grad, a.shape())

              def fd_loop(
                cpu: Cpu,
                shape: Span<USize>,
                base: Span<Float32>,
                eps: Float32,
                grad: Span<Float32>,
                i: USize,
              ) -> Span<Float32> =
                if i >= base.len() then
                  grad
                else
                  let orig = base[i] in
                  let lp = Check::eval_unary(cpu.from_span(base.set(i, orig + eps), shape)).item() in
                  let lm = Check::eval_unary(cpu.from_span(base.set(i, orig - eps), shape)).item() in
                  Check::fd_loop(cpu, shape, base, eps, grad.set(i, (lp - lm) / (2.0 * eps)), i + 1)

            struct Print
              extern def print(text: Text) noa from "volute_runtime__print_utf8"
            """
            ).lstrip()
        )
        self.assertEqual(output, "ok\n")

    @unittest.skipUnless(
        HAS_WGPU, "wgpu-native library not installed in build/wgpu-native"
    )
    def test_wgpu_demo_end_to_end(self) -> None:
        demo = REPO_ROOT / "app" / "tensor_demo.volute"
        output = run_wgpu_file(demo)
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


def run_volute_file(entry_path: Path) -> str:
    parsed = parser.Parser().parse_program(entry_path, SRC_ROOT)
    config = vocab.build_config()
    checked = tir.elaborate(parsed, "Main", config)
    lowered = perceus.apply(mir.lower(checked))
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "Main"
        entry_bin = dist.build(lowered, out, opt_level="1")
        proc = subprocess.run(
            (str(entry_bin.resolve()),),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or proc.stderr:
            raise AssertionError(
                f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc.stdout


def run_wgpu_file(entry_path: Path) -> str:
    assert CLANG is not None
    parsed = parser.Parser().parse_program(entry_path, SRC_ROOT)
    config = vocab.build_config()
    checked = tir.elaborate(parsed, "Main", config)
    lowered = perceus.apply(mir.lower(checked))
    unit = llvm.emit(lowered)
    rt = REPO_ROOT / "volute" / "runtime"
    wgpu_c = SRC_ROOT / "tensor" / "wgpu_native.c"
    wgpu_inc = WGPU_ROOT / "include"
    wgpu_lib = WGPU_ROOT / "lib"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        ll_path = root / "Main.ll"
        ffi_path = root / "Main_ffi.c"
        exe = root / "Main"
        ll_path.write_text(unit.ir, encoding="utf-8")
        ffi_path.write_text(unit.ffi, encoding="utf-8")
        subprocess.run(
            (
                CLANG,
                "-O1",
                "-Wno-override-module",
                f"-I{rt}",
                f"-I{wgpu_inc}",
                str(ll_path),
                str(ffi_path),
                str(rt / "volute_runtime.c"),
                str(wgpu_c),
                f"-L{wgpu_lib}",
                f"-Wl,-rpath,{wgpu_lib}",
                "-lwgpu_native",
                "-lm",
                "-o",
                str(exe),
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run((str(exe),), capture_output=True, text=True, check=False)
        if proc.returncode != 0 or proc.stderr:
            raise AssertionError(
                f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc.stdout
