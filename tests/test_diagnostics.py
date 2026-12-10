import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from volute import cli, source
from volute.excepts import CompilerError, InternalError, TypeCheckError, UserError
from volute.parser import ParseError, Parser

__all__ = ["DiagnosticTests"]


#
# Public API
#


class DiagnosticTests(unittest.TestCase):
    def test_location_link(self) -> None:
        loc = source.Loc(
            source.File(Path("dir/my file.volute"), ""),
            source.Span(source.Cursor(12, 2, 4), source.Cursor(15, 2, 7)),
        )
        self.assertEqual(loc.as_link(), "dir/my file.volute:3:5")
        self.assertEqual(loc.span.beg.line, 2)

    def test_cli_formats_user_error_subclasses(self) -> None:
        loc = source.Loc(
            source.File(Path("input.volute"), ""),
            source.Span(source.Cursor(0, 0, 0), source.Cursor(0, 0, 0)),
        )
        for error_type in (UserError, ParseError, TypeCheckError):
            error = error_type(loc, "type-mismatch", "example diagnostic")
            self.assertIsInstance(error, CompilerError)
            self.assertIs(error.loc, loc)
            self.assertEqual(error.id, "type-mismatch")
            stderr = io.StringIO()
            with (
                self.subTest(error_type=error_type),
                patch("sys.argv", ["volute", "build", "input.volute", "Main"]),
                patch.object(Path, "read_bytes", return_value=b""),
                patch.object(Parser, "parse", side_effect=error),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as raised,
            ):
                cli.main()
            self.assertEqual(raised.exception.code, 1)
            self.assertEqual(
                stderr.getvalue(),
                "input.volute:1:1: error[type-mismatch]: example diagnostic\n",
            )
        ice = InternalError("broken invariant", loc)
        self.assertIsInstance(ice, CompilerError)
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["volute", "build", "input.volute", "Main"]),
            patch.object(Path, "read_bytes", return_value=b""),
            patch.object(Parser, "parse", side_effect=ice),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            cli.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(
            stderr.getvalue(),
            "input.volute:1:1: internal compiler error: broken invariant\n",
        )


if __name__ == "__main__":
    unittest.main()
