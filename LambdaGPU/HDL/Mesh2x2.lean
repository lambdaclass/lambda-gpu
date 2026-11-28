import LambdaHDL
import LambdaGPU.HDL.PipedTileCore

/-!
# True Hierarchical 2×2 Multi-Core GPU Mesh with Direct Hardware Tile NoC (`LambdaGPU.HDL.Mesh2x2`)

Instantiates **4 × `PipedTileCore`** as true hierarchical submodules (`u_core0`..`u_core3`,
NEVER flattened!) connected by a **Direct Core-to-Core 128-bit Hardware Tile NoC**:
- Core `(x, y)` executing `TILE_SEND dstCore, dstQ, tReg` streams a 4×4 tile (4 cycles × 128b)
  DIRECTLY from its `TMEM` into `dstCore`'s hardware `TQUEUE[dstQ]` — **0 DRAM bytes spilled!**
- Full non-blocking per-core 128-bit split-transaction external DRAM ports (`c0..c3_ext_*`)
  so all 4 cores stream simultaneously at up to 512 bits/cycle aggregate bandwidth!
- Preserves true `PipedTileCore` module hierarchy through CIRCT `firtool`, Verilator, AND Yosys!
-/

namespace LambdaGPU.HDL

open LambdaHDL HExpr LambdaHDL.Builder

private def coreChild : HModule := pipedTileCore "PipedTileCore"

private def coreOut (c : Nat) (portName : String) (ty : HType) : HExpr ty :=
  .ref ty s!"u_core{c}_{portName}"

/-- True hierarchical 2×2 Multi-Core Mesh (`4 × PipedTileCore` + Direct Hardware Tile NoC). -/
def lambdaMesh2x2 : HModule :=
  buildModule "LambdaMesh2x2" do
    let startRun ← inputBit "start_run"
    let gridDim  ← inputBV "grid_dim" 4

    for c in [0:4] do
      let _ ← inputBV  s!"c{c}_warp_en" 4
      let _ ← inputBit s!"c{c}_imem_we"
      let _ ← inputBV  s!"c{c}_imem_waddr" 8
      let _ ← inputBV  s!"c{c}_imem_wdata" 64
      let _ ← inputBit s!"c{c}_ext_req_ready"
      let _ ← inputBit s!"c{c}_ext_resp_valid"
      let _ ← inputBV  s!"c{c}_ext_resp_tag" 8
      let _ ← inputBV  s!"c{c}_ext_resp_d0" 32
      let _ ← inputBV  s!"c{c}_ext_resp_d1" 32
      let _ ← inputBV  s!"c{c}_ext_resp_d2" 32
      let _ ← inputBV  s!"c{c}_ext_resp_d3" 32

    -- 1-cycle registered Tile NoC Router (cuts inter-core combinational loops cleanly!)
    for d in [0:4] do
      let _ ← reg (ty := .bit) s!"noc_r{d}_v" false
      let _ ← reg (ty := .bit) s!"noc_r{d}_q" false
      let _ ← reg (ty := .bv 2) s!"noc_r{d}_row" 0#2
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d0" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d1" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d2" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d3" 0#32

    -- Instantiate 4 × `PipedTileCore` hierarchically (`u_core0`..`u_core3`)!
    for c in [0:4] do
      let _ ← submod s!"u_core{c}" coreChild [
        { portName := "start_run",        ty := .bit,   expr := startRun },
        { portName := "warp_enable_mask", ty := .bv 4,  expr := bvRef 4 s!"c{c}_warp_en" },
        { portName := "core_id",          ty := .bv 4,  expr := .litBV (BitVec.ofNat 4 c) },
        { portName := "block_id",         ty := .bv 4,  expr := .litBV (BitVec.ofNat 4 c) },
        { portName := "grid_dim",         ty := .bv 4,  expr := gridDim },
        { portName := "imem_we",          ty := .bit,   expr := bitRef s!"c{c}_imem_we" },
        { portName := "imem_waddr",       ty := .bv 8,  expr := bvRef 8 s!"c{c}_imem_waddr" },
        { portName := "imem_wdata",       ty := .bv 64, expr := bvRef 64 s!"c{c}_imem_wdata" },
        { portName := "ext_req_ready",    ty := .bit,   expr := bitRef s!"c{c}_ext_req_ready" },
        { portName := "ext_resp_valid",   ty := .bit,   expr := bitRef s!"c{c}_ext_resp_valid" },
        { portName := "ext_resp_tag",     ty := .bv 8,  expr := bvRef 8 s!"c{c}_ext_resp_tag" },
        { portName := "ext_resp_d0",      ty := .bv 32, expr := bvRef 32 s!"c{c}_ext_resp_d0" },
        { portName := "ext_resp_d1",      ty := .bv 32, expr := bvRef 32 s!"c{c}_ext_resp_d1" },
        { portName := "ext_resp_d2",      ty := .bv 32, expr := bvRef 32 s!"c{c}_ext_resp_d2" },
        { portName := "ext_resp_d3",      ty := .bv 32, expr := bvRef 32 s!"c{c}_ext_resp_d3" },
        { portName := "noc_rx_valid",     ty := .bit,   expr := bitRef s!"noc_r{c}_v" },
        { portName := "noc_rx_q",         ty := .bit,   expr := bitRef s!"noc_r{c}_q" },
        { portName := "noc_rx_row",       ty := .bv 2,  expr := bvRef 2 s!"noc_r{c}_row" },
        { portName := "noc_rx_d0",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d0" },
        { portName := "noc_rx_d1",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d1" },
        { portName := "noc_rx_d2",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d2" },
        { portName := "noc_rx_d3",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d3" },
        { portName := "noc_tx_ready",     ty := .bit,   expr := .litBit true }
      ]

    -- Direct 4×4 Registered Hardware Tile NoC Switch
    for d in [0:4] do
      let dBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 d)
      let matchSrc (s : Nat) : HExpr .bit :=
        coreOut s "noc_tx_valid" .bit &&& (coreOut s "noc_tx_dst_core" (.bv 2) === dBV)
      let anyM := matchSrc 0 ||| matchSrc 1 ||| matchSrc 2 ||| matchSrc 3
      let selQ := priorityMux [
        (matchSrc 0, coreOut 0 "noc_tx_dst_q" .bit),
        (matchSrc 1, coreOut 1 "noc_tx_dst_q" .bit),
        (matchSrc 2, coreOut 2 "noc_tx_dst_q" .bit)
      ] (coreOut 3 "noc_tx_dst_q" .bit)
      let selRow := priorityMux [
        (matchSrc 0, coreOut 0 "noc_tx_row" (.bv 2)),
        (matchSrc 1, coreOut 1 "noc_tx_row" (.bv 2)),
        (matchSrc 2, coreOut 2 "noc_tx_row" (.bv 2))
      ] (coreOut 3 "noc_tx_row" (.bv 2))
      let selWord (p : String) : HExpr (.bv 32) := priorityMux [
        (matchSrc 0, coreOut 0 p (.bv 32)),
        (matchSrc 1, coreOut 1 p (.bv 32)),
        (matchSrc 2, coreOut 2 p (.bv 32))
      ] (coreOut 3 p (.bv 32))

      alwaysRule s!"rule_noc_route_to_c{d}" do
        assign (⟨s!"noc_r{d}_v"⟩ : RegRef .bit) anyM
        assign (⟨s!"noc_r{d}_q"⟩ : RegRef .bit) selQ
        assign (⟨s!"noc_r{d}_row"⟩ : RegRef (.bv 2)) selRow
        assign (⟨s!"noc_r{d}_d0"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d0")
        assign (⟨s!"noc_r{d}_d1"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d1")
        assign (⟨s!"noc_r{d}_d2"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d2")
        assign (⟨s!"noc_r{d}_d3"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d3")

    -- Top-level status, aggregate perf counters, and per-core external DRAM requests
    output "all_done"
      (coreOut 0 "done" .bit &&& coreOut 1 "done" .bit &&& coreOut 2 "done" .bit &&& coreOut 3 "done" .bit)
    output "total_retired"
      (coreOut 0 "perf_retired_out" (.bv 32) + coreOut 1 "perf_retired_out" (.bv 32) +
       coreOut 2 "perf_retired_out" (.bv 32) + coreOut 3 "perf_retired_out" (.bv 32))
    output "total_mma_ops"
      (coreOut 0 "perf_mma_out" (.bv 32) + coreOut 1 "perf_mma_out" (.bv 32) +
       coreOut 2 "perf_mma_out" (.bv 32) + coreOut 3 "perf_mma_out" (.bv 32))
    output "total_noc_tiles"
      (coreOut 0 "perf_noc_out" (.bv 32) + coreOut 1 "perf_noc_out" (.bv 32) +
       coreOut 2 "perf_noc_out" (.bv 32) + coreOut 3 "perf_noc_out" (.bv 32))

    for c in [0:4] do
      output s!"c{c}_done"           (coreOut c "done" .bit)
      output s!"c{c}_cycles"         (coreOut c "perf_cycles_out" (.bv 32))
      output s!"c{c}_ext_req_valid"  (coreOut c "ext_req_valid" .bit)
      output s!"c{c}_ext_req_we"     (coreOut c "ext_req_we" .bit)
      output s!"c{c}_ext_req_burst"  (coreOut c "ext_req_burst" .bit)
      output s!"c{c}_ext_req_addr"   (coreOut c "ext_req_addr" (.bv 16))
      output s!"c{c}_ext_req_tag"    (coreOut c "ext_req_tag" (.bv 8))
      output s!"c{c}_ext_req_wmask"  (coreOut c "ext_req_wmask" (.bv 4))
      output s!"c{c}_ext_req_wdata0" (coreOut c "ext_req_wdata0" (.bv 32))
      output s!"c{c}_ext_req_wdata1" (coreOut c "ext_req_wdata1" (.bv 32))
      output s!"c{c}_ext_req_wdata2" (coreOut c "ext_req_wdata2" (.bv 32))
      output s!"c{c}_ext_req_wdata3" (coreOut c "ext_req_wdata3" (.bv 32))

/-- Complete true hierarchical 2×2 Mesh design (`TileScoreboardCtrl` + `PipedTileCore` + `LambdaMesh2x2`). -/
def lambdaMesh2x2Design : HDesign :=
  { top := "LambdaMesh2x2", modules := [tileScoreboardCtrl, coreChild, lambdaMesh2x2] }

end LambdaGPU.HDL
