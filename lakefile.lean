import Lake
open Lake DSL

package «lambda-gpu» where
  version := v!"0.1.0"

require «sparkle» from git
  "https://github.com/Verilean/sparkle.git" @ "161e821ee1f1c2b37da578f4f26c55d1315c1651"

@[default_target]
lean_lib «LambdaGPU» where
  roots := #[`LambdaGPU]

lean_exe «lambda-gpu-smoke» where
  root := `LambdaGPU.SmokeMain

lean_exe «lambda-gpu-golden» where
  root := `LambdaGPU.GoldenMain

lean_exe «lambda-gpu-cosim» where
  root := `LambdaGPU.CoSimGen

lean_exe «lambda-gpu-tile-cosim» where
  root := `LambdaGPU.TileCoSimGen
