#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  λ-GPU Yosys Xilinx 7-Series PPA & ABC9 Timing Comparison"
echo "  Sparkle v1 (Unpipelined LUTRAM) vs. lambda-hdl v2 (4-Stage SyncBRAM)"
echo "========================================================================"

echo ""
echo ">>> [1/4] Sparkle v1 Unpipelined TileCore — Xilinx 7-Series PPA"
yosys -p "read_verilog -sv bench/v1_sparkle/lambda_gpu_tile_core.sv; synth_xilinx -top LambdaGPU_RTL_TileCore_lambdaTileCore -family xc7; stat" \
  | awk '/=== LambdaGPU_RTL_TileCore_lambdaTileCore ===/,/Estimated number/'

echo ""
echo ">>> [2/4] lambda-hdl v2 4-Stage PipedTileCore — Xilinx 7-Series PPA (+BF16 +NoC +128b DRAM +SyncBRAM)"
yosys -p "read_verilog -sv -DSYNTHESIS gen/PipedTileCore.sv; synth_xilinx -top PipedTileCore -family xc7; stat" \
  | awk '/=== PipedTileCore ===/,/Estimated number/'

echo ""
echo ">>> [3/4] Yosys ABC9 Xilinx 7-Series Logic-Level Depth (AIG lev + Mapped levB)"
echo "  Sparkle v1 Unpipelined TileCore:"
yosys -p "read_verilog -sv bench/v1_sparkle/lambda_gpu_tile_core.sv; synth_xilinx -top LambdaGPU_RTL_TileCore_lambdaTileCore -family xc7" \
  | grep -E "ABC: Mapping|ABC:.*and =" | tail -n 3
echo "  lambda-hdl v2 6-Stage PipedTileCore (+TileScoreboardCtrl u_sb):"
yosys -p "read_verilog -sv -DSYNTHESIS gen/PipedTileCore.sv; synth_xilinx -top PipedTileCore -family xc7" \
  | grep -E "ABC: Mapping|ABC:.*and =" | head -n 4

echo ""
echo ">>> [4/4] lambda-hdl v2 True Hierarchical 2x2 Mesh (4x PipedTileCore preserved)"
yosys -p "read_verilog -sv -DSYNTHESIS gen/LambdaMesh2x2.sv; hierarchy -check -top LambdaMesh2x2; stat" \
  | awk '/=== LambdaMesh2x2 ===/,/PipedTileCore/'
