"""Bazel rules and macros for compiling Volute libraries and native/browser binaries."""

load("@emsdk//emscripten_toolchain:wasm_rules.bzl", "wasm_cc_binary")
load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")

VOLUTE_TOOLCHAIN_TYPE = "//bazel:toolchain_type"

_NOT_EMSCRIPTEN = select({
    "@platforms//os:emscripten": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

_WASM_LINKOPTS = select({
    "@platforms//cpu:wasm64": [
        "-sALLOW_MEMORY_GROWTH=1",
        "-sMEMORY64=1",
    ],
    "//conditions:default": [
        "-sALLOW_MEMORY_GROWTH=1",
    ],
})

def _has(ctx, attr_name):
    return ctx.target_platform_has_constraint(
        getattr(ctx.attr, attr_name)[platform_common.ConstraintValueInfo],
    )

def _target_host_and_arch(ctx):
    if _has(ctx, "_cpu_wasm64"):
        return "browser", "wasm64"
    if _has(ctx, "_cpu_wasm32") or _has(ctx, "_os_emscripten"):
        return "browser", "wasm32"
    if _has(ctx, "_cpu_aarch64"):
        return "native", "aarch64"
    return "native", "x86_64"

def _volute_compile_impl(ctx):
    toolchain = ctx.toolchains[VOLUTE_TOOLCHAIN_TYPE].volute
    host, arch = _target_host_and_arch(ctx)

    c_out = ctx.outputs.out_c
    h_out = ctx.outputs.out_h
    stem = c_out.path[:-2]

    args = ctx.actions.args()
    args.add("-m", "volute.cli")
    args.add("build")
    args.add(ctx.file.src)
    args.add(ctx.attr.entry)
    args.add("--target", host)
    args.add("--arch", arch)
    args.add("--emit-c")
    args.add("--output", stem)

    inputs = depset(
        direct = [ctx.file.src] + ctx.files.srcs,
        transitive = [toolchain.compiler_srcs],
    )

    ctx.actions.run(
        executable = toolchain.python,
        arguments = [args],
        inputs = inputs,
        outputs = [c_out, h_out],
        env = {"PYTHONPATH": toolchain.pythonpath},
        mnemonic = "VoluteCompile",
        progress_message = "Compiling Volute %s (%s/%s)" % (ctx.label, host, arch),
    )

    return [DefaultInfo(files = depset([c_out, h_out]))]

volute_compile = rule(
    implementation = _volute_compile_impl,
    doc = "Emit a C11 translation unit (.c) and C ABI header (.h) from a Volute entry file.",
    attrs = {
        "src": attr.label(
            mandatory = True,
            allow_single_file = [".volute"],
            doc = "Entry `.volute` source file.",
        ),
        "entry": attr.string(
            mandatory = True,
            doc = "Struct name containing static `main()`.",
        ),
        "srcs": attr.label_list(
            allow_files = True,
            doc = "Additional `.volute` library modules or `include_str` asset files.",
        ),
        "out_c": attr.output(mandatory = True),
        "out_h": attr.output(mandatory = True),
        "_os_emscripten": attr.label(default = "@platforms//os:emscripten"),
        "_cpu_wasm32": attr.label(default = "@platforms//cpu:wasm32"),
        "_cpu_wasm64": attr.label(default = "@platforms//cpu:wasm64"),
        "_cpu_aarch64": attr.label(default = "@platforms//cpu:aarch64"),
    },
    toolchains = [VOLUTE_TOOLCHAIN_TYPE],
)

def _volute_browser_html_impl(ctx):
    html_out = ctx.actions.declare_file(ctx.label.name + ".html")
    content = """\
<!doctype html>
<meta charset="utf-8">
<title>{title}</title>
<pre id="output"></pre>
<script>
var Module = {{
  voluteWrite: function(text) {{
    document.getElementById("output").append(text);
  }},
}};
</script>
<script src="{script}"></script>
""".format(title = ctx.attr.title, script = ctx.attr.js_name)
    ctx.actions.write(output = html_out, content = content)
    return [
        DefaultInfo(
            files = depset([html_out], transitive = [ctx.attr.wasm_bundle[DefaultInfo].files]),
        ),
    ]

_volute_browser_html = rule(
    implementation = _volute_browser_html_impl,
    attrs = {
        "title": attr.string(mandatory = True),
        "js_name": attr.string(mandatory = True),
        "wasm_bundle": attr.label(mandatory = True),
    },
)

def volute_library(
        name,
        src,
        entry,
        srcs = [],
        deps = [],
        copts = [],
        tags = [],
        visibility = None,
        **kwargs):
    """Compile a Volute program to C11 and expose it as a `cc_library`."""
    volute_compile(
        name = name + "_codegen",
        src = src,
        entry = entry,
        srcs = srcs,
        out_c = name + ".c",
        out_h = name + ".h",
        tags = tags,
        visibility = ["//visibility:private"],
    )
    cc_library(
        name = name,
        srcs = [name + ".c"],
        hdrs = [name + ".h"],
        copts = ["-std=c11"] + copts,
        deps = ["//volute/runtime:runtime"] + deps,
        tags = tags,
        visibility = visibility,
        **kwargs
    )

def volute_binary(
        name,
        src,
        entry,
        srcs = [],
        deps = [],
        copts = [],
        linkopts = [],
        tags = [],
        visibility = None,
        **kwargs):
    """Build a native executable from a Volute entry file."""
    lib_name = name + "_lib"
    volute_library(
        name = lib_name,
        src = src,
        entry = entry,
        srcs = srcs,
        deps = deps,
        copts = copts,
        tags = tags,
        visibility = ["//visibility:private"],
    )
    cc_binary(
        name = name,
        deps = ["//volute/runtime:main", ":" + lib_name],
        linkopts = linkopts,
        target_compatible_with = _NOT_EMSCRIPTEN,
        tags = tags,
        visibility = visibility,
        **kwargs
    )

def volute_browser_binary(
        name,
        src,
        entry,
        srcs = [],
        deps = [],
        copts = [],
        linkopts = [],
        visibility = None):
    """Build an Emscripten browser bundle (.js, .wasm, and .html) from a Volute entry file."""
    lib_name = name + "_lib"
    cc_name = name + "_cc"
    wasm_name = name + "_wasm"

    volute_library(
        name = lib_name,
        src = src,
        entry = entry,
        srcs = srcs,
        deps = deps,
        copts = copts,
        tags = ["manual"],
        visibility = ["//visibility:private"],
    )
    cc_binary(
        name = cc_name,
        deps = ["//volute/runtime:main", ":" + lib_name],
        linkopts = _WASM_LINKOPTS + linkopts,
        target_compatible_with = ["@platforms//os:emscripten"],
        tags = ["manual"],
        visibility = ["//visibility:private"],
    )
    wasm_cc_binary(
        name = wasm_name,
        cc_target = ":" + cc_name,
        outputs = [
            cc_name + ".js",
            cc_name + ".wasm",
        ],
        visibility = ["//visibility:private"],
    )
    _volute_browser_html(
        name = name,
        title = name,
        js_name = cc_name + ".js",
        wasm_bundle = ":" + wasm_name,
        visibility = visibility,
    )
