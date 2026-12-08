import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import cast
from unittest.mock import patch

from snail import __main__, feedback
from snail.excepts import TypeCheckError, UserError
from snail.parser import ParseError, Parser

__all__ = ["DiagnosticTests", "FeedbackTests"]


#
# Public API
#


class DiagnosticTests(unittest.TestCase):
    def test_location_link(self) -> None:
        loc = feedback.Loc(
            feedback.Module(Path("dir/my file.snail"), ""),
            feedback.Span(feedback.Cursor(12, 2, 4), feedback.Cursor(15, 2, 7)),
        )
        self.assertEqual(loc.as_link(), "dir/my file.snail:3:5")
        self.assertEqual(loc.span.beg.line, 2)

    def test_cli_formats_user_error_subclasses(self) -> None:
        loc = feedback.Loc(
            feedback.Module(Path("input.snail"), ""),
            feedback.Span(feedback.Cursor(0, 0, 0), feedback.Cursor(0, 0, 0)),
        )
        for error_type in (UserError, ParseError, TypeCheckError):
            error = error_type(loc, "type-mismatch", "example diagnostic")
            self.assertIs(error.loc, loc)
            self.assertEqual(error.id, "type-mismatch")
            stderr = io.StringIO()
            with (
                self.subTest(error_type=error_type),
                patch("sys.argv", ["snail", "build", "input.snail"]),
                patch.object(Path, "read_bytes", return_value=b""),
                patch.object(Parser, "parse", side_effect=error),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as raised,
            ):
                __main__.main()
            self.assertEqual(raised.exception.code, 1)
            self.assertEqual(
                stderr.getvalue(),
                "input.snail:1:1: error[type-mismatch]: example diagnostic\n",
            )

    def test_cli_reports_a_tool_failure_at_no_location(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main.snail"
            path.write_text("def main(): unit = ();")
            result = subprocess.run(
                (sys.executable, "-m", "snail", "build", str(path)),
                cwd=directory,
                env={**os.environ, "PATH": ""},
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 1)
        self.assertTrue(
            result.stderr.startswith("error[tool-failed]: cannot run wasm-"),
            result.stderr,
        )


class FeedbackTests(unittest.TestCase):
    def test_kind_is_colored_on_a_terminal_only(self) -> None:
        loc = feedback.Loc(
            feedback.Module(Path("input.snail"), ""),
            feedback.Span(feedback.Cursor(0, 0, 0), feedback.Cursor(0, 0, 0)),
        )
        plain = "input.snail:1:1: error[type-mismatch]: message\n"
        colored = "input.snail:1:1: \033[1;31merror[type-mismatch]\033[0m: message\n"
        for terminal, no_color, written in (
            (True, "", colored),
            (True, "1", plain),
            (False, "", plain),
        ):
            stderr = Terminal() if terminal else io.StringIO()
            with (
                self.subTest(terminal=terminal, no_color=no_color),
                patch.dict("os.environ", {"NO_COLOR": no_color}),
                redirect_stderr(stderr),
            ):
                feedback.print("message", id="type-mismatch", loc=loc)
            self.assertEqual(stderr.getvalue(), written)

    def test_kind_is_the_ids(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            feedback.print("Serving", id="serving-page")
            feedback.print("cannot read", id="io-failed")
        written = "info[serving-page]: Serving\nerror[io-failed]: cannot read\n"
        self.assertEqual(stderr.getvalue(), written)
        with self.assertRaises(KeyError):
            feedback.print("message", id=cast(feedback.DiagnosticId, "no-such-id"))


#
# Test helpers
#


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


if __name__ == "__main__":
    unittest.main()
