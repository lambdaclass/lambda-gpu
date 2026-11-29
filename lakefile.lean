import Lake
open Lake DSL

package «lambda-gpu» where
  version := v!"0.2.0"

require «lambda-hdl» from git
  "https://github.com/unbalancedparentheses/lambda-hdl" @ "d746a1a"

@[default_target]
lean_lib «LambdaGPU» where
  roots := #[`LambdaGPU]

lean_exe «lambda-gpu-golden» where
  root := `LambdaGPU.GoldenMain

lean_exe «lambda-gpu-gen» where
  root := `LambdaGPU.GenMain

lean_exe «lambda-gpu-gemm-refinement» where
  root := `LambdaGPU.Examples.GemmRefinement
