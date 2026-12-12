import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from tests.test_backend import compile_text, elaborate_text, main_program, run
from volute import dist, formatter, llvm, parser, source, vocab
from volute.excepts import UserError

__all__ = ["CoroutineTests"]

CLANG = shutil.which("clang")
HAS_TOOLS = CLANG is not None


#
# Native fcontext coroutine & forced-unwind tests
#


class CoroutineTests(unittest.TestCase):
    def test_await_parser_formatter_and_diagnostics(self) -> None:
        src = textwrap.dedent("""\
            struct Ops
              def step(x: Int32, k: Cont<Int32>) = k.resume(x + 1)

            struct Main
              def work(ops: Ops) -> Int32 =
                let a = await Ops::step(10) in
                let b = await ops.step(a) in
                b
              def main() = ()
            """)
        f = source.File(Path("coro.volute"), src)
        formatted = formatter.format_source(f)
        self.assertIn("await Ops::step(10)", formatted)
        self.assertIn("await ops.step(a)", formatted)
        self.assertEqual(
            formatter.format_source(source.File(Path("coro.volute"), formatted)),
            formatted,
        )
        # Parse roundtrip
        parsed = parser.Parser().parse(source.File(Path("coro.volute"), formatted))
        self.assertTrue(parsed.definitions)

        # `await` is rejected inside `noa`.
        with self.assertRaises(UserError) as err_noa:
            elaborate_text(
                textwrap.dedent("""\
                    struct Ops
                      def step(k: Cont<Int32>) = k.resume(1)
                    struct Main
                      def bad() noa -> Int32 = await Ops::step()
                      def main() = ()
                    """)
            )
        self.assertEqual(err_noa.exception.id, "noa-violation")

        # `await` callee must take `Cont<T>` as its last parameter and return `Unit`.
        with self.assertRaises(UserError) as err_param:
            elaborate_text(
                textwrap.dedent("""\
                    struct Ops
                      def step(x: Int32) = ()
                    struct Main
                      def bad() = await Ops::step(1)
                      def main() = ()
                    """)
            )
        self.assertEqual(err_param.exception.id, "type-mismatch")

        with self.assertRaises(UserError) as err_ret:
            elaborate_text(
                textwrap.dedent("""\
                    struct Ops
                      def step(k: Cont<Int32>) -> Int32 = 0
                    struct Main
                      def bad() -> Int32 = await Ops::step()
                      def main() = ()
                    """)
            )
        self.assertEqual(err_ret.exception.id, "type-mismatch")

        # Excess trait type arguments on `await Trait<...>::op(...)` are rejected.
        with self.assertRaises(UserError) as err_targs:
            elaborate_text(
                textwrap.dedent("""\
                    trait AsyncOp<T> =
                      def op(self, k: Cont<T>)
                    struct S
                    impl S: AsyncOp<Int32> =
                      def op(self, k: Cont<Int32>) = k.resume(1)
                    struct Main
                      def bad() -> Int32 = await AsyncOp<Int32, Int64>::op(S {})
                      def main() = ()
                    """)
            )
        self.assertEqual(err_targs.exception.id, "type-argument-count")

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_fcontext_assembly_all_six_targets(self) -> None:
        assert CLANG is not None
        rt = dist.runtime_dir().resolve()
        cases = (
            ("x86_64-unknown-linux-gnu", "fcontext_x86_64_sysv.S"),
            ("x86_64-apple-darwin", "fcontext_x86_64_sysv.S"),
            ("x86_64-w64-windows-gnu", "fcontext_x86_64_win.S"),
            ("aarch64-unknown-linux-gnu", "fcontext_aarch64_aapcs.S"),
            ("aarch64-apple-darwin", "fcontext_aarch64_aapcs.S"),
            ("aarch64-w64-windows-gnu", "fcontext_aarch64_win.S"),
        )
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            for triple, filename in cases:
                with self.subTest(triple=triple, filename=filename):
                    obj = out_dir / f"{triple}.o"
                    proc = subprocess.run(
                        (
                            CLANG,
                            f"--target={triple}",
                            "-c",
                            str(rt / filename),
                            "-o",
                            str(obj),
                        ),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_await_resume_bind_and_multiframe_suspension(self) -> None:
        decls = textwrap.dedent("""\
            struct Ops
              def add_one(x: Int32, k: Cont<Int32>) = k.resume(x + 1)
              def echo_text(msg: Text, k: Cont<Text>) =
                let t = k.bind(msg.concat("!")) in
                t.run()
              def give_unit(k: Cont<Unit>) = k.resume(())
              def give_generic<T>(val: T, k: Cont<T>) = k.resume(val)
              def instance_mul(self, x: Int32, k: Cont<Int32>) = k.resume(x * 3)

            struct Worker { seed: Int32, label: Text }
            impl Worker: TaskFn =
              def run(self) =
                let a = Worker::deep_a(self.seed) in
                let msg = await Ops::echo_text(self.label) in
                let _ = await Ops::give_unit() in
                let b: Int64 = await Ops::give_generic(Int64(a)) in
                let c = await Ops {}.instance_mul(a) in
                Print::print(fmt("a={} b={} c={} msg={}\\n", a, b, c, msg))

            impl Worker =
              def deep_a(n: Int32) -> Int32 = Worker::deep_b(n) + 10
              def deep_b(n: Int32) -> Int32 =
                let v = await Ops::add_one(n) in
                v * 2
            """)
        body = (
            'let w = Worker { seed = 5, label = fmt("hi{}", 7) } in '
            "Task::start(w, Task::default_stack_size()).run()"
        )
        # deep_b(5) = (5+1)*2 = 12; deep_a(5) = 22; b = 22; c = 66; msg = hi7!
        self.assertEqual(run(main_program(body, decls)), "a=22 b=22 c=66 msg=hi7!\n")

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_interleaved_concurrent_fibers(self) -> None:
        # Two fibers cooperatively hand off control via `Cont<Text>` across 3 turns!
        decls = textwrap.dedent("""\
            struct Handoff
              def start_b(first_msg: Text, ka: Cont<Text>) =
                let tb = Task::start(FiberB { ka = ka, incoming = first_msg }, Task::default_stack_size()) in
                tb.run()

              def bounce(reply: Text, other: Cont<Text>, self_k: Cont<Text>) =
                other.resume(reply);
                # Wait: `other` runs until it completes or hands back; here `self_k` is resumed next.
                let _ = self_k in
                ()

            struct FiberB { ka: Cont<Text>, incoming: Text }
            impl FiberB: TaskFn =
              def run(self) =
                Print::print(fmt("B got {}\\n", self.incoming));
                self.ka.resume(fmt("pong{}", 1))

            struct FiberA { tag: Int32 }
            impl FiberA: TaskFn =
              def run(self) =
                Print::print("A start\\n");
                let r1 = await Handoff::start_b(fmt("ping{}", self.tag)) in
                Print::print(fmt("A got {}\\n", r1));
                let r2 = await Handoff::start_b(fmt("ping{}", self.tag + 1)) in
                Print::print(fmt("A done {}\\n", r2))
            """)
        body = "Task::start(FiberA { tag = 1 }, Task::default_stack_size()).run()"
        self.assertEqual(
            run(main_program(body, decls)),
            "A start\nB got ping1\nA got pong1\nB got ping2\nA done pong1\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_100k_ping_pong_trampoline_o1_stack(self) -> None:
        decls = textwrap.dedent("""\
            struct Ping
              def step(n: Int32, k: Cont<Int32>) = k.resume(n - 1)

            struct Runner { count: Int32 }
            impl Runner: TaskFn =
              def run(self) =
                let final_n = Runner::loop(self.count, 0) in
                Print::print(fmt("done={}\\n", final_n))

            impl Runner =
              def loop(n: Int32, acc: Int32) -> Int32 =
                if n == 0 then
                  acc
                else
                  let nxt = await Ping::step(n) in
                  Runner::loop(nxt, acc + 1)
            """)
        # 100,000 synchronous `await` -> `k.resume` round trips in O(1) stack at `-O0`!
        body = (
            "Task::start(Runner { count = 100000 }, Task::default_stack_size()).run()"
        )
        self.assertEqual(run(main_program(body, decls)), "done=100000\n")

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_double_resume_and_double_run_trap(self) -> None:
        # 1. Double `Cont::resume` traps.
        double_resume = textwrap.dedent("""\
            struct Bad
              def dup_resume(k: Cont<Int32>) =
                k.resume(1);
                k.resume(2)

            struct Body
            impl Body: TaskFn =
              def run(self) =
                let _ = await Bad::dup_resume() in
                ()
            """)
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "Task::start(Body {}, Task::default_stack_size()).run()",
                    double_resume,
                )
            )

        # 2. `Cont::bind` followed by `Cont::resume` traps.
        bind_then_resume = textwrap.dedent("""\
            struct Bad
              def both(k: Cont<Int32>) =
                let t = k.bind(1) in
                let _ = t in
                k.resume(2)

            struct Body
            impl Body: TaskFn =
              def run(self) =
                let _ = await Bad::both() in
                ()
            """)
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "Task::start(Body {}, Task::default_stack_size()).run()",
                    bind_then_resume,
                )
            )

        # 3. Double `Task::run` traps.
        double_run = textwrap.dedent("""\
            struct Body
            impl Body: TaskFn =
              def run(self) = ()
            """)
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "let t = Task::start(Body {}, Task::default_stack_size()) in t.run(); t.run()",
                    double_run,
                )
            )

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_abandoned_cont_and_task_forced_unwind_drop_zero_leaks(self) -> None:
        # Abandoning an unresumed `Cont<T>` runs `Drop::drop` and Perceus RC
        # cleanup on EVERY live local across multiple nested call frames on the
        # fiber stack, leaving ZERO leaked bytes (`volute_report_leaks() == 0`).
        decls = textwrap.dedent("""\
            struct Guard { id: Int32, label: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({}:{})\\n", self.id, self.label))

            struct Ops
              def abandon(k: Cont<Int32>) =
                Print::print("abandoning\\n");
                let _ = k in
                Print::print("abandoned\\n")

              def bind_and_drop(k: Cont<Guard>) =
                Print::print("binding\\n");
                let t = k.bind(Guard { id = 99, label = fmt("bound{}", 99) }) in
                let _ = t in
                Print::print("unbound_dropped\\n")

            struct UnwindBody { mode: Int32 }
            impl UnwindBody: TaskFn =
              def run(self) =
                let g1 = Guard { id = 1, label = fmt("outer{}", 1) } in
                let s1 = [Guard { id = 2, label = fmt("span{}", 2) }].span() in
                let _ = UnwindBody::mid(self.mode) in
                Print::print(fmt("UNREACHABLE {} {}\\n", g1.id, s1.len()))

            impl UnwindBody =
              def mid(mode: Int32) -> Int32 =
                let g3 = Arc::new(Guard { id = 3, label = fmt("arc{}", 3) }) in
                let r = UnwindBody::inner(mode) in
                r + g3.get().id

              def inner(mode: Int32) -> Int32 =
                let g4 = Guard { id = 4, label = fmt("inner{}", 4) } in
                if mode == 0 then
                  let v = await Ops::abandon() in
                  v + g4.id
                else
                  let g5 = await Ops::bind_and_drop() in
                  g5.id + g4.id
            """)
        body = textwrap.dedent("""\
            Task::start(UnwindBody { mode = 0 }, Task::default_stack_size()).run();
            Task::start(UnwindBody { mode = 1 }, Task::default_stack_size()).run();
            let unrun = Task::start(
              UnrunBody { g = Guard { id = 77, label = fmt("never{}", 77) } },
              Task::default_stack_size(),
            ) in
            let _ = unrun in
            Print::print("all_clean\\n")
            """)
        unrun_decl = textwrap.dedent("""\
            struct UnrunBody { g: Guard }
            impl UnrunBody: TaskFn =
              def run(self) = Print::print(fmt("UNREACHABLE {}\\n", self.g.id))
            """)
        output = run(main_program(body, decls + "\n" + unrun_decl))
        expected = (
            "abandoning\n"
            "drop(4:inner4)\n"
            "drop(3:arc3)\n"
            "drop(2:span2)\n"
            "drop(1:outer1)\n"
            "abandoned\n"
            "binding\n"
            "drop(99:bound99)\n"
            "drop(4:inner4)\n"
            "drop(3:arc3)\n"
            "drop(2:span2)\n"
            "drop(1:outer1)\n"
            "unbound_dropped\n"
            "drop(77:never77)\n"
            "all_clean\n"
        )
        self.assertEqual(output, expected)
        # Also verify `-O2 -flto` compiles and force-unwinds cleanly with zero leaks.
        with tempfile.TemporaryDirectory() as directory:
            entry = dist.build(
                compile_text(main_program(body, decls + "\n" + unrun_decl)),
                Path(directory) / "coro_o2",
                opt_level="2",
            )
            proc = subprocess.run(
                (str(entry),), capture_output=True, text=True, check=True
            )
            self.assertEqual(proc.stderr, "")
            self.assertEqual(proc.stdout, expected)

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_nested_forced_unwind_fiber_holding_another_cont(self) -> None:
        # Fiber X holds a live `Cont<Int32>` for suspended Fiber Y when Fiber X
        # itself is abandoned; unwinding X must re-entrantly unwind Y with zero leaks.
        decls = textwrap.dedent("""\
            struct Guard { tag: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.tag))

            struct Ops
              def handoff_to_x(ky: Cont<Int32>) =
                Task::start(FiberX { ky = ky }, Task::default_stack_size()).run()

              def abandon_x(kx: Cont<Int32>) =
                Print::print("drop_x\\n");
                let _ = kx in
                Print::print("after_x\\n")

            struct FiberY
            impl FiberY: TaskFn =
              def run(self) =
                let gy = Guard { tag = fmt("y{}", 1) } in
                let v = await Ops::handoff_to_x() in
                Print::print(fmt("UNREACHABLE {} {}\\n", v, gy.tag))

            struct FiberX { ky: Cont<Int32> }
            impl FiberX: TaskFn =
              def run(self) =
                let gx = Guard { tag = fmt("x{}", 1) } in
                let v = await Ops::abandon_x() in
                self.ky.resume(v);
                Print::print(fmt("UNREACHABLE {}\\n", gx.tag))
            """)
        body = "Task::start(FiberY {}, Task::default_stack_size()).run()"
        self.assertEqual(
            run(main_program(body, decls)),
            "drop_x\ndrop(x1)\ndrop(y1)\nafter_x\n",
        )

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_nested_handler_await_cont_never_and_stack_overflow_guard(self) -> None:
        # 1. An inner fiber's await handler calls `await` on the outer fiber;
        #    both resuming AND abandoning the outer fiber work cleanly with zero leaks.
        nested_handler = textwrap.dedent("""\
            struct Guard { tag: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.tag))

            struct Ops
              def outer_resume(k: Cont<Int32>) = k.resume(40)
              def outer_abandon(k: Cont<Int32>) =
                let _ = k in
                Print::print("outer_abandoned\\n")

              def inner_handler(abandon: Bool, ki: Cont<Int32>) =
                if abandon then
                  let v = await Ops::outer_abandon() in
                  ki.resume(v)
                else
                  let v = await Ops::outer_resume() in
                  ki.resume(v + 2)

            struct Inner { abandon: Bool }
            impl Inner: TaskFn =
              def run(self) =
                let gi = Guard { tag = fmt("inner{}", 1) } in
                let res = await Ops::inner_handler(self.abandon) in
                Print::print(fmt("inner_res={} {}\\n", res, gi.tag))

            struct Outer { abandon: Bool }
            impl Outer: TaskFn =
              def run(self) =
                let go = Guard { tag = fmt("outer{}", 1) } in
                Task::start(Inner { abandon = self.abandon }, Task::default_stack_size()).run();
                Print::print(fmt("outer_done {}\\n", go.tag))
            """)
        self.assertEqual(
            run(
                main_program(
                    "Task::start(Outer { abandon = false }, Task::default_stack_size()).run();"
                    "Task::start(Outer { abandon = true }, Task::default_stack_size()).run()",
                    nested_handler,
                )
            ),
            "drop(inner1)\n"
            "inner_res=42 inner1\n"
            "drop(outer1)\n"
            "outer_done outer1\n"
            "drop(inner1)\n"
            "drop(outer1)\n"
            "outer_abandoned\n",
        )

        # 2. `await` on `Cont<Never>` diverges cleanly (in `if` branch with sibling RC).
        cont_never = textwrap.dedent("""\
            struct Guard { tag: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.tag))

            struct Abort
              def stop(k: Cont<Never>) =
                let _ = k in
                Print::print("stopped\\n")

            struct NeverBody
            impl NeverBody: TaskFn =
              def run(self) =
                let g = Guard { tag = fmt("n{}", 1) } in
                let x: Int32 = if false then 1 else await Abort::stop() in
                Print::print(fmt("UNREACHABLE {} {}\\n", x, g.tag))
            """)
        self.assertEqual(
            run(
                main_program(
                    "Task::start(NeverBody {}, Task::default_stack_size()).run()",
                    cont_never,
                )
            ),
            "drop(n1)\nstopped\n",
        )

        # 3. Overflowing `stack_size` traps cleanly instead of wrapping to 0.
        overflow_body = textwrap.dedent("""\
            struct Empty
            impl Empty: TaskFn =
              def run(self) = ()
            """)
        with self.assertRaises(subprocess.CalledProcessError):
            run(
                main_program(
                    "Task::start(Empty {}, 18446744073709551615).run()",
                    overflow_body,
                )
            )

        # 4. Queued resumed fiber's `resume_slot` RC/`Drop` payload is dropped
        #    (zero leaks) when an outer await abandons the enclosing trampoline.
        queued_resume_unwind = textwrap.dedent("""\
            struct Guard { tag: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.tag))

            struct Ops
              def outer_abandon(k: Cont<Int32>) =
                let _ = k in
                Print::print("abandoned\\n")

              def resume_then_abandon(use_bind: Bool, ki: Cont<Guard>) =
                let payload = Guard { tag = fmt("res{}", 1) } in
                if use_bind then
                  ki.bind(payload).run();
                  let _ = await Ops::outer_abandon() in ()
                else
                  ki.resume(payload);
                  let _ = await Ops::outer_abandon() in ()

            struct Inner { use_bind: Bool }
            impl Inner: TaskFn =
              def run(self) =
                let gi = Guard { tag = fmt("inner{}", 1) } in
                let r = await Ops::resume_then_abandon(self.use_bind) in
                Print::print(fmt("UNREACHABLE {} {}\\n", gi.tag, r.tag))

            struct Outer { use_bind: Bool }
            impl Outer: TaskFn =
              def run(self) =
                Task::start(Inner { use_bind = self.use_bind }, Task::default_stack_size()).run()
            """)
        self.assertEqual(
            run(
                main_program(
                    "Task::start(Outer { use_bind = false }, Task::default_stack_size()).run();"
                    "Task::start(Outer { use_bind = true }, Task::default_stack_size()).run()",
                    queued_resume_unwind,
                )
            ),
            "drop(res1)\ndrop(inner1)\nabandoned\n"
            "drop(res1)\ndrop(inner1)\nabandoned\n",
        )

        # 5. `await` inside `Drop::drop` during normal scope exit (direct and via `Arc`)
        #    traps cleanly instead of unwinding past compiler-generated RC helpers.
        for drop_body in (
            "let _ = BadDrop { tag = 1 } in ()",
            "let _ = Arc::new(BadDrop { tag = 1 }) in ()",
        ):
            drop_await = textwrap.dedent(f"""\
                struct Ops
                  def abandon(k: Cont<Unit>) =
                    let _ = k in ()

                struct BadDrop {{ tag: Int32 }}
                impl BadDrop: Drop =
                  def drop(self) = await Ops::abandon()

                struct Driver
                impl Driver: TaskFn =
                  def run(self) =
                    {drop_body}
                """)
            with tempfile.TemporaryDirectory() as td:
                binary = dist.build(
                    compile_text(
                        main_program(
                            "Task::start(Driver {}, Task::default_stack_size()).run()",
                            drop_await,
                        )
                    ),
                    Path(td) / "main",
                )
                proc = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("await called outside of a Task", proc.stderr)

    def test_zero_cost_no_landingpad_for_noa_or_empty_live_rc(self) -> None:
        src = main_program(
            "show(Pure::compute(10))",
            textwrap.dedent("""\
                struct Pure
                  def leaf(x: Int32) noa -> Int32 = x + 1
                  def compute(x: Int32) noa -> Int32 = Pure::leaf(x) * 2
                """),
        )
        ir_text = llvm.emit(compile_text(src)).ir
        # Pure `noa` functions carry zero landing pads and zero personality pointers.
        compute_ir = ir_text.split(
            'define internal tailcc i32 @"volute_main_Pure_compute"'
        )[1].split("\n}\n")[0]
        self.assertNotIn("personality", compute_ir)
        self.assertNotIn("invoke", compute_ir)
        self.assertNotIn("landingpad", compute_ir)

        # Windows targets emit SEH personality (`__gcc_personality_seh0`).
        win_src = main_program(
            "Task::start(W {}, Task::default_stack_size()).run()",
            textwrap.dedent("""\
                struct W
                impl W: TaskFn =
                  def run(self) = ()
                """),
        )
        win_ir = llvm.emit(
            compile_text(
                win_src,
                vocab.BuildConfig(
                    os="windows", arch="x86_64", triple="x86_64-w64-windows-gnu"
                ),
            )
        ).ir
        self.assertIn('personality ptr @"__gcc_personality_seh0"', win_ir)
        self.assertNotIn("__gcc_personality_v0", win_ir)

        # Builtin `Cont` name, `extern def` with `Cont<T>`, and multi-impl 0-param `await`.
        with self.assertRaises(UserError) as err:
            elaborate_text("struct Cont { x: Int32 }\nstruct Main\n  def main() = ()\n")
        self.assertEqual(err.exception.id, "duplicate-name")

        with self.assertRaises(UserError) as err:
            elaborate_text(
                textwrap.dedent("""\
                    struct Ext
                      extern def bad(k: Cont<Int32>) from "bad_sym"
                    struct Main
                      def main() = ()
                    """)
            )
        self.assertEqual(err.exception.id, "extern-signature")

        with self.assertRaises(UserError) as err:
            elaborate_text(
                textwrap.dedent("""\
                    trait BadOp<T> =
                      def op(self) -> Unit
                    struct S
                    impl S: BadOp<Int32> =
                      def op(self) = ()
                    impl S: BadOp<Int64> =
                      def op(self) = ()
                    struct Main
                      def main() = await (S {}).op()
                    """)
            )
        self.assertEqual(err.exception.id, "type-mismatch")

    @unittest.skipUnless(HAS_TOOLS, "clang is required")
    def test_trmc_forced_unwind_drops_partial_chain_zero_leaks(self) -> None:
        # Forced coroutine unwind mid-way through a TRMC `lmap$into` drops the
        # already-allocated partial chain (ending in the `NULL` hole) with zero leaks.
        decls = textwrap.dedent("""\
            struct Guard { tag: Text }
            impl Guard: Drop =
              def drop(self) = Print::print(fmt("drop({})\\n", self.tag))

            enum List
              | Nil
              | Cons { g: Guard, n: Int64, tail: Arc<List> }

            struct Ops
              def step(n: Int64, k: Cont<Int64>) =
                if n == 3 then
                  let _ = k in
                  Print::print("abort_at_3\\n")
                else
                  k.resume(n * 10)

              def build(n: Int64, acc: Arc<List>) -> Arc<List> =
                if n <= 0 then acc
                else Ops::build(
                  n - 1,
                  Arc::new(List::Cons {
                    g = Guard { tag = fmt("in{}", n) },
                    n = n,
                    tail = acc,
                  }),
                )

              def trmc_map(xs: Arc<List>) -> Arc<List> =
                match xs.get() with
                  | List::Nil -> Arc::new(List::Nil)
                  | List::Cons { g, n, tail } ->
                    let v = await Ops::step(n) in
                    let _ = g in
                    Arc::new(List::Cons {
                      g = Guard { tag = fmt("out{}", v) },
                      n = v,
                      tail = Ops::trmc_map(tail),
                    })

            struct Driver
            impl Driver: TaskFn =
              def run(self) =
                let xs = Ops::build(4, Arc::new(List::Nil)) in
                let _ = Ops::trmc_map(xs) in
                Print::print("UNREACHABLE\\n")
            """)
        prog = compile_text(
            main_program(
                "Task::start(Driver {}, Task::default_stack_size()).run()",
                decls,
            )
        )
        self.assertTrue(any(f.name.endswith("trmc_map$into") for f in prog.functions))
        out = run(
            main_program(
                "Task::start(Driver {}, Task::default_stack_size()).run()",
                decls,
            )
        )
        # Nodes 1 and 2 constructed into partial chain (`out10`, `out20`), then unwind
        # at node 3 drops in-flight `in3`, remaining `in4`, and partial chain `out10`/`out20`.
        self.assertIn("abort_at_3\n", out)
        self.assertIn("drop(out10)\n", out)
        self.assertIn("drop(out20)\n", out)
        self.assertIn("drop(in3)\n", out)
        self.assertIn("drop(in4)\n", out)
        self.assertNotIn("UNREACHABLE", out)
