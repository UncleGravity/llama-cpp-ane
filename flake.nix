{
  description = "Research ggml backend for Apple Neural Engine";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    llama-cpp-src = {
      url = "github:ggml-org/llama.cpp/a95a11e5b834057e684712963f90bbb730f4745c";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, llama-cpp-src }:
    let
      systems = [ "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      mkApp = drv: name: {
        type = "app";
        program = "${drv}/bin/${name}";
      };
    in {
      packages = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          ane = pkgs.callPackage ./package.nix {
            llamaCppSrc = llama-cpp-src;
          };
        in {
          inherit (ane)
            ane-backend
            ane-gemm
            ane-llama-cli
            llama-cpp-dl
            ;
          default = ane.default;
        });

      apps = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          ane = pkgs.callPackage ./package.nix {
            llamaCppSrc = llama-cpp-src;
          };
        in {
          ane-gemm = mkApp ane.ane-gemm "ane_gemm";
          ane-llama-cli = mkApp ane.ane-llama-cli "ane-llama-cli";
          default = mkApp ane.ane-llama-cli "ane-llama-cli";
        });

      devShells = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in {
          default = pkgs.mkShell {
            packages = [
              pkgs.cmake
              pkgs.git
              pkgs.ninja
              pkgs.pkg-config
            ];
          };
        });
    };
}
