{
  description = "lambda-gpu (λ-GPU): Formally verified 64-bit 4-stage pipelined Tile-Dataflow + SIMT GPU built on lambda-hdl + CIRCT";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system:
          f {
            pkgs = import nixpkgs { inherit system; };
          });
    in {
      devShells = forAllSystems ({ pkgs }:
        let
          leanRelease =
            let
              sys = pkgs.stdenv.hostPlatform.system;
              asset = {
                "x86_64-linux" = {
                  name = "linux";
                  sha256 = "0l0vjmyvnzv3hm2wj3vxqdhz9pr4l557188ilpxydfmllric1map";
                };
              }.${sys} or (throw "Unsupported system ${sys}; add sha256 for Lean v4.32.1");
            in pkgs.stdenv.mkDerivation {
              pname = "lean4-release";
              version = "4.32.1";
              src = pkgs.fetchurl {
                url = "https://github.com/leanprover/lean4/releases/download/v4.32.1/lean-4.32.1-${asset.name}.tar.zst";
                sha256 = asset.sha256;
              };
              nativeBuildInputs = [ pkgs.zstd ]
                ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.autoPatchelfHook ];
              buildInputs = pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
              autoPatchelfIgnoreMissingDeps = true;
              dontConfigure = true;
              dontBuild = true;
              dontStrip = true;
              dontFixup = pkgs.stdenv.hostPlatform.isDarwin;
              unpackPhase = "tar --zstd -xf $src";
              installPhase = "mkdir -p $out && cp -R lean-4.32.1-${asset.name}/. $out/";
            };
        in {
          default = pkgs.mkShell {
            packages = with pkgs; [
              leanRelease
              circt       # firtool: industrial FIRRTL 4.0 -> hierarchical SystemVerilog
              nextpnr
              clang
              gcc
              gnumake
              git
              verilator
              iverilog
              yosys
              z3
              python3
            ];
            shellHook = ''
              export CC=cc
              export CXX=c++
            '';
          };
        });
    };
}
