#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  λ-GPU Yosys Hardware Synthesis & FPGA Resource Report (Xilinx 7-series)"
echo "========================================================================"

run_yosys() {
  local file="$1"
  local top="$2"
  local label="$3"
  echo ""
  echo "--- $label ($file :: $top) ---"
  yosys -p "read_verilog -sv $file; synth_xilinx -top $top -family xc7; stat" 2>&1 \
    | awk '/=== .* ===/,/Estimated number/'
}

run_yosys sim/salu.sv LambdaGPU_RTL_saluSig "Scalar ALU (32-bit)"
run_yosys sim/valu.sv LambdaGPU_RTL_valuSig "Vector Lane ALU (32-bit + MAC + DP4A)"
run_yosys sim/bf16_mul.sv LambdaGPU_RTL_BF16_bf16MulSig "BFloat16 Multiplier (BF16)"
run_yosys sim/lambda_gpu_core.sv LambdaGPU_RTL_Core_lambdaCore "Phase 1+2 Full 4-Lane x 4-Warp SIMT Core"
run_yosys sim/lambda_gpu_tile_core.sv LambdaGPU_RTL_TileCore_lambdaTileCore "Phase 3 3-Engine TileCore (SIMT + TQUEUE + DMA + W_MMA + TMEM)"
