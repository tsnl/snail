import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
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
                patch("sys.argv", ["snail", "build", "input.snail", "Main"]),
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


class FeedbackTests(unittest.TestCase):
    def test_kind_is_colored_on_a_terminal_only(self) -> None:
        loc = feedback.Loc(
            feedback.Module(Path("input.snail"), ""),
            feedback.Span(feedback.Cursor(0, 0, 0), feedback.Cursor(0, 0, 0)),
        )
        for terminal, no_color, written in (
            (True, "", "input.snail:1:1: \033[1;31merror[id]\033[0m: message\n"),
            (True, "1", "input.snail:1:1: error[id]: message\n"),
            (False, "", "input.snail:1:1: error[id]: message\n"),
        ):
            stderr = Terminal() if terminal else io.StringIO()
            with (
                self.subTest(terminal=terminal, no_color=no_color),
                patch.dict("os.environ", {"NO_COLOR": no_color}),
                redirect_stderr(stderr),
            ):
                feedback.print("message", kind="error", loc=loc, id="id")
            self.assertEqual(stderr.getvalue(), written)


#
# Test helpers
#


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


if __name__ == "__main__":
    unittest.main()
