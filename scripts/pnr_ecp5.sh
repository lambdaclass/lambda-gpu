#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  λ-GPU v2.7 Real Post-Route FPGA Place-and-Route Timing (Lattice ECP5)"
echo "  Yosys synth_ecp5 + nextpnr-ecp5 --85k --package CABGA381 --speed 8 --freq 80"
echo "========================================================================"

mkdir -p gen/pnr
yosys -q -p "read_verilog -sv -DSYNTHESIS gen/PipedTileCore.sv; synth_ecp5 -top PipedTileCore -json gen/pnr/PipedTileCore.json"
nextpnr-ecp5 --85k --package CABGA381 --speed 8 --freq 80 --out-of-context --timing-allow-fail --placer heap --router router1 \
  --json gen/pnr/PipedTileCore.json 2>&1 \
  | tee gen/pnr/pnr_ecp5.log \
  | grep -E "(Device utilisation:|TRELLIS_COMB:|TRELLIS_FF:|DP16KD:|MULT18X18D:|ns logic,|Max frequency for clock|Info: Program finished)"
