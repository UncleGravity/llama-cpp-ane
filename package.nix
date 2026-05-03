{
  lib,
  stdenv,
  cmake,
  ninja,
  writeShellScriptBin,
  symlinkJoin,
  llamaCppSrc,
}:

let
  commonLlamaFlags = [
    "-DBUILD_SHARED_LIBS=ON"
    "-DGGML_BACKEND_DL=ON"
    "-DLLAMA_BUILD_COMMON=ON"
    "-DLLAMA_BUILD_TOOLS=ON"
    "-DLLAMA_BUILD_TESTS=OFF"
    "-DLLAMA_BUILD_EXAMPLES=OFF"
    "-DLLAMA_BUILD_SERVER=ON"
    "-DLLAMA_CURL=OFF"
    "-DLLAMA_TOOLS_INSTALL=OFF"
    "-DGGML_METAL=OFF"
    "-DGGML_ACCELERATE=OFF"
    "-DGGML_BLAS=OFF"
  ];

  dynamicLibraryPathVar =
    if stdenv.hostPlatform.isDarwin then "DYLD_LIBRARY_PATH" else "LD_LIBRARY_PATH";

  llama-cpp-dl = stdenv.mkDerivation {
    pname = "ane-llama-cpp-dl";
    version = "pinned";
    src = llamaCppSrc;

    nativeBuildInputs = [
      cmake
      ninja
    ];

    cmakeFlags = commonLlamaFlags;

    buildPhase = ''
      runHook preBuild
      cmake --build .
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall

      mkdir -p "$out/bin" "$out/lib" "$out/include/ggml"
      cp bin/llama-cli "$out/bin/"

      if [ -e bin/libggml-cpu.so ]; then
        cp -P bin/libggml-cpu.so "$out/bin/"
      fi

      find bin -maxdepth 1 \( -name 'lib*.so*' -o -name 'lib*.dylib' \) \
        ! -name 'libggml-cpu.so' \
        -exec cp -P {} "$out/lib/" \;
      find lib -maxdepth 1 \( -name 'lib*.so*' -o -name 'lib*.dylib' \) \
        -exec cp -P {} "$out/lib/" \; 2>/dev/null || true

      cp -R "$src/ggml/include/." "$out/include/ggml/"

      runHook postInstall
    '';

    meta = {
      description = "llama.cpp built with ggml dynamic backend loading for ANE";
      platforms = [ "aarch64-darwin" ];
    };
  };

  ane-backend = stdenv.mkDerivation {
    pname = "ggml-ane-backend";
    version = "local";
    src = ./.;

    nativeBuildInputs = [
      cmake
      ninja
    ];

    cmakeFlags = [
      "-DANE_BUILD_EXAMPLES=OFF"
      "-DLLAMA_CPP_DIR=${llamaCppSrc}"
      "-DLLAMA_CPP_BUILD_DIR=${llama-cpp-dl}"
    ];

    installPhase = ''
      runHook preInstall
      cmake --install . --prefix "$out"
      runHook postInstall
    '';

    meta = {
      description = "Out-of-tree ggml backend for Apple Neural Engine experiments";
      platforms = [ "aarch64-darwin" ];
    };
  };

  ane-gemm = stdenv.mkDerivation {
    pname = "ane-gemm";
    version = "local";
    src = ./examples/gemm;

    nativeBuildInputs = [
      cmake
      ninja
    ];

    installPhase = ''
      runHook preInstall
      cmake --install . --prefix "$out"
      runHook postInstall
    '';

    meta = {
      description = "Standalone Apple Neural Engine GEMM example";
      platforms = [ "aarch64-darwin" ];
    };
  };

  ane-llama-cli-unwrapped = writeShellScriptBin "ane-llama-cli" ''
    set -e
    export GGML_BACKEND_PATH="${ane-backend}/lib/libggml-ane.so"
    export ${dynamicLibraryPathVar}="${llama-cpp-dl}/lib:${llama-cpp-dl}/bin:${ane-backend}/lib''${${dynamicLibraryPathVar}:+:''${${dynamicLibraryPathVar}}}"
    exec "${llama-cpp-dl}/bin/llama-cli" "$@"
  '';

  ane-llama-cli = symlinkJoin {
    name = "ane-llama-cli";
    paths = [ ane-llama-cli-unwrapped ];
    passthru = {
      inherit ane-backend llama-cpp-dl;
    };
  };
in
{
  inherit
    ane-backend
    ane-gemm
    ane-llama-cli
    llama-cpp-dl
    ;

  default = ane-llama-cli;
}
