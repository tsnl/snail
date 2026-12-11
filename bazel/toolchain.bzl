"""Bazel toolchain definition for the Volute compiler."""

VoluteToolchainInfo = provider(
    doc = "Toolchain metadata for invoking the Volute compiler.",
    fields = {
        "python": "FilesToRunProvider for the Python 3.14 interpreter with tree-sitter-volute.",
        "compiler_srcs": "depset of Volute compiler and stdlib source files.",
        "pythonpath": "Directory containing the `volute` package inside the execroot.",
    },
)

def _volute_toolchain_impl(ctx):
    # `compiler_entry` is `<root>/volute/cli.py`; strip `/volute/cli.py` (or `volute/cli.py`)
    # so this toolchain works both in the main repo and when consumed as an external module.
    entry_path = ctx.file.compiler_entry.path
    pkg_dir = entry_path.rsplit("/", 2)[0] if entry_path.count("/") >= 2 else "."
    return [
        platform_common.ToolchainInfo(
            volute = VoluteToolchainInfo(
                python = ctx.attr.python[DefaultInfo].files_to_run,
                compiler_srcs = ctx.attr.compiler_srcs[DefaultInfo].files,
                pythonpath = pkg_dir,
            ),
        ),
    ]

volute_toolchain = rule(
    implementation = _volute_toolchain_impl,
    attrs = {
        "python": attr.label(
            mandatory = True,
            executable = True,
            cfg = "exec",
            doc = "Python 3.14 interpreter with tree-sitter-volute installed.",
        ),
        "compiler_entry": attr.label(
            mandatory = True,
            allow_single_file = True,
            doc = "`volute/cli.py`, used to locate the `volute` package root in execroot.",
        ),
        "compiler_srcs": attr.label(
            mandatory = True,
            doc = "Filegroup of Volute compiler Python files and standard library sources.",
        ),
    },
)
