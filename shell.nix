{
  sources ? import ./npins,
  pkgs ? import sources.nixpkgs { },
  # Blender, Chromium and the Vulkan drivers. Nothing that `make` or the tests
  # run uses them, so CI passes false and enters a much smaller shell.
  withGraphics ? true,
}:

let
  linux = pkgs.stdenv.hostPlatform.isLinux;
  lavapipe = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.${pkgs.stdenv.hostPlatform.parsed.cpu.name}.json";
in
# What `make` and the tests run: uv with Python for the compiler, tree-sitter
# to generate the parser, ninja + clang to compile native C11, and emscripten
# for browser targets.
# `editors/zed/pin-grammar.sh` runs toml-cli and moreutils' sponge.
# CI enters this same shell.
pkgs.mkShell (
  {
    packages =
      with pkgs;
      [
        npins
        git
        coreutils
        gnumake
        nixfmt
        clang
        ninja
        emscripten
        python3
        uv
        tree-sitter
        toml-cli
        moreutils
      ]
      ++ lib.optionals withGraphics [
        chromium
        blender
      ];
  }
  // pkgs.lib.optionalAttrs (withGraphics && linux) {
    LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
    VK_ADD_DRIVER_FILES = lavapipe;
  }
)
