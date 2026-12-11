"""Repository rule locating the Python environment with tree-sitter-volute."""

def _volute_python_impl(repository_ctx):
    python = repository_ctx.os.environ.get("VOLUTE_PYTHON")
    if not python:
        workspace_root = repository_ctx.path(Label("//:pyproject.toml")).dirname
        venv_python = workspace_root.get_child(".venv").get_child("bin").get_child("python")
        if venv_python.exists:
            python = str(venv_python)
    if not python:
        found = repository_ctx.which("python3")
        if found == None:
            fail("Could not find Python 3.14 interpreter; run `make sync` or set VOLUTE_PYTHON.")
        python = str(found)

    repository_ctx.file(
        "python.sh",
        content = "#!/usr/bin/env bash\nset -euo pipefail\nexec \"{python}\" \"$@\"\n".format(
            python = python,
        ),
        executable = True,
    )
    repository_ctx.file(
        "BUILD.bazel",
        content = """\
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "python",
    srcs = ["python.sh"],
    visibility = ["//visibility:public"],
)
""",
    )

_volute_python_repo = repository_rule(
    implementation = _volute_python_impl,
    environ = ["VOLUTE_PYTHON"],
    local = True,
)

def _volute_python_ext_impl(_module_ctx):
    _volute_python_repo(name = "volute_python")

volute_python_ext = module_extension(
    implementation = _volute_python_ext_impl,
)
