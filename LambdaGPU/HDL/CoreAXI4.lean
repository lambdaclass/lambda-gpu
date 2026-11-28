import LambdaHDL
import LambdaGPU.HDL.PipedTileCore

/-!
# Hierarchical ARM AMBA AXI4 GPU Core (`LambdaGPU.HDL.CoreAXI4`)

True hierarchical SoC-ready GPU core instantiating:
1. `u_core : PipedTileCore` — 4-stage pipelined Tile-Dataflow + SIMT GPU core with
   2-stage pipelined `W_MMA_BF16`/`W_MMA_I8`, 15 × `syncBRAM`, and Direct Tile NoC
2. `u_axi4 : SplitToAXI4Bridge` — `lambda-hdl` v0.6's formally verified 128-bit
   ARM AMBA AXI4 (IHI 0022E) Master bridge (all 7 stability monitors proved **UNSAT**
   for all time $t \in [0, \infty)$ by Z3 unbounded $k$-induction!)

Preserves true module hierarchy (`PipedTileCore` + `SplitToAXI4Bridge`) through
CIRCT `firtool`, Verilator, and Yosys!
-/

namespace LambdaGPU.HDL

open LambdaHDL HExpr LambdaHDL.Builder LambdaHDL.Protocols.AXI4

private def coreMod : HModule := pipedTileCore "PipedTileCore"
private def axi4Mod : HModule := splitToAXI4Bridge "SplitToAXI4Bridge"

def lambdaGPUCoreAXI4 : HModule :=
  buildModule "LambdaGPUCoreAXI4" do
    -- Control & IMEM load ports
    let startRun  ← inputBit "start_run"
    let warpMask  ← inputBV  "warp_enable_mask" 4
    let coreId    ← inputBV  "core_id" 4
    let blockId   ← inputBV  "block_id" 4
    let gridDim   ← inputBV  "grid_dim" 4
    let imemWe    ← inputBit "imem_we"
    let imemWaddr ← inputBV  "imem_waddr" 8
    let imemWdata ← inputBV  "imem_wdata" 64

    -- Standard ARM AMBA AXI4 128-bit Slave -> Master inputs
    let awReady ← inputBit "m_axi_awready"
    let wReady  ← inputBit "m_axi_wready"
    let bValid  ← inputBit "m_axi_bvalid"
    let bId     ← inputBV  "m_axi_bid" 8
    let bResp   ← inputBV  "m_axi_bresp" 2
    let arReady ← inputBit "m_axi_arready"
    let rValid  ← inputBit "m_axi_rvalid"
    let rId     ← inputBV  "m_axi_rid" 8
    let rData   ← inputBV  "m_axi_rdata" 128
    let rResp   ← inputBV  "m_axi_rresp" 2
    let rLast   ← inputBit "m_axi_rlast"

    -- Instantiate `PipedTileCore` (`u_core`) wired to `u_axi4`
    let uCore ← submod "u_core" coreMod [
      { portName := "start_run",        ty := .bit,   expr := startRun },
      { portName := "warp_enable_mask", ty := .bv 4,  expr := warpMask },
      { portName := "core_id",          ty := .bv 4,  expr := coreId },
      { portName := "block_id",         ty := .bv 4,  expr := blockId },
      { portName := "grid_dim",         ty := .bv 4,  expr := gridDim },
      { portName := "imem_we",          ty := .bit,   expr := imemWe },
      { portName := "imem_waddr",       ty := .bv 8,  expr := imemWaddr },
      { portName := "imem_wdata",       ty := .bv 64, expr := imemWdata },
      { portName := "ext_req_ready",    ty := .bit,   expr := .ref .bit    "u_axi4_req_ready" },
      { portName := "ext_resp_valid",   ty := .bit,   expr := .ref .bit    "u_axi4_resp_valid" },
      { portName := "ext_resp_tag",     ty := .bv 8,  expr := .ref (.bv 8) "u_axi4_resp_tag" },
      { portName := "ext_resp_d0",      ty := .bv 32, expr := .ref (.bv 32) "u_axi4_resp_d0" },
      { portName := "ext_resp_d1",      ty := .bv 32, expr := .ref (.bv 32) "u_axi4_resp_d1" },
      { portName := "ext_resp_d2",      ty := .bv 32, expr := .ref (.bv 32) "u_axi4_resp_d2" },
      { portName := "ext_resp_d3",      ty := .bv 32, expr := .ref (.bv 32) "u_axi4_resp_d3" },
      { portName := "noc_rx_valid",     ty := .bit,   expr := .litBit false },
      { portName := "noc_rx_q",         ty := .bit,   expr := .litBit false },
      { portName := "noc_rx_row",       ty := .bv 2,  expr := .litBV 0#2 },
      { portName := "noc_rx_d0",        ty := .bv 32, expr := .litBV 0#32 },
      { portName := "noc_rx_d1",        ty := .bv 32, expr := .litBV 0#32 },
      { portName := "noc_rx_d2",        ty := .bv 32, expr := .litBV 0#32 },
      { portName := "noc_rx_d3",        ty := .bv 32, expr := .litBV 0#32 },
      { portName := "noc_tx_ready",     ty := .bit,   expr := .litBit true }
    ]

    -- Instantiate formally verified `SplitToAXI4Bridge` (`u_axi4`, supports 4-beat ARLEN=3 DMA bursts!)
    let uAxi4 ← submod "u_axi4" axi4Mod [
      { portName := "req_valid",     ty := .bit,    expr := uCore.out "ext_req_valid" .bit },
      { portName := "req_we",        ty := .bit,    expr := uCore.out "ext_req_we" .bit },
      { portName := "req_burst",     ty := .bit,    expr := uCore.out "ext_req_burst" .bit },
      { portName := "req_addr",      ty := .bv 16,  expr := uCore.out "ext_req_addr" (.bv 16) },
      { portName := "req_tag",       ty := .bv 8,   expr := uCore.out "ext_req_tag" (.bv 8) },
      { portName := "req_wmask",     ty := .bv 4,   expr := uCore.out "ext_req_wmask" (.bv 4) },
      { portName := "req_wdata0",    ty := .bv 32,  expr := uCore.out "ext_req_wdata0" (.bv 32) },
      { portName := "req_wdata1",    ty := .bv 32,  expr := uCore.out "ext_req_wdata1" (.bv 32) },
      { portName := "req_wdata2",    ty := .bv 32,  expr := uCore.out "ext_req_wdata2" (.bv 32) },
      { portName := "req_wdata3",    ty := .bv 32,  expr := uCore.out "ext_req_wdata3" (.bv 32) },
      { portName := "m_axi_awready", ty := .bit,    expr := awReady },
      { portName := "m_axi_wready",  ty := .bit,    expr := wReady },
      { portName := "m_axi_bvalid",  ty := .bit,    expr := bValid },
      { portName := "m_axi_bid",     ty := .bv 8,   expr := bId },
      { portName := "m_axi_bresp",   ty := .bv 2,   expr := bResp },
      { portName := "m_axi_arready", ty := .bit,    expr := arReady },
      { portName := "m_axi_rvalid",  ty := .bit,    expr := rValid },
      { portName := "m_axi_rid",     ty := .bv 8,   expr := rId },
      { portName := "m_axi_rdata",   ty := .bv 128, expr := rData },
      { portName := "m_axi_rresp",   ty := .bv 2,   expr := rResp },
      { portName := "m_axi_rlast",   ty := .bit,    expr := rLast }
    ]

    -- Core status & perf outputs
    output "done"             (uCore.out "done" .bit)
    output "perf_cycles_out"  (uCore.out "perf_cycles_out" (.bv 32))
    output "perf_retired_out" (uCore.out "perf_retired_out" (.bv 32))
    output "perf_mma_out"     (uCore.out "perf_mma_out" (.bv 32))

    -- Standard ARM AMBA AXI4 128-bit Master outputs
    output "m_axi_awvalid" (uAxi4.out "m_axi_awvalid" .bit)
    output "m_axi_awid"    (uAxi4.out "m_axi_awid" (.bv 8))
    output "m_axi_awaddr"  (uAxi4.out "m_axi_awaddr" (.bv 32))
    output "m_axi_awlen"   (uAxi4.out "m_axi_awlen" (.bv 8))
    output "m_axi_awsize"  (uAxi4.out "m_axi_awsize" (.bv 3))
    output "m_axi_awburst" (uAxi4.out "m_axi_awburst" (.bv 2))
    output "m_axi_wvalid"  (uAxi4.out "m_axi_wvalid" .bit)
    output "m_axi_wdata"   (uAxi4.out "m_axi_wdata" (.bv 128))
    output "m_axi_wstrb"   (uAxi4.out "m_axi_wstrb" (.bv 16))
    output "m_axi_wlast"   (uAxi4.out "m_axi_wlast" .bit)
    output "m_axi_bready"  (uAxi4.out "m_axi_bready" .bit)
    output "m_axi_arvalid" (uAxi4.out "m_axi_arvalid" .bit)
    output "m_axi_arid"    (uAxi4.out "m_axi_arid" (.bv 8))
    output "m_axi_araddr"  (uAxi4.out "m_axi_araddr" (.bv 32))
    output "m_axi_arlen"   (uAxi4.out "m_axi_arlen" (.bv 8))
    output "m_axi_arsize"  (uAxi4.out "m_axi_arsize" (.bv 3))
    output "m_axi_arburst" (uAxi4.out "m_axi_arburst" (.bv 2))
    output "m_axi_rready"  (uAxi4.out "m_axi_rready" .bit)

def lambdaGPUCoreAXI4Design : HDesign :=
  { top := "LambdaGPUCoreAXI4", modules := [tileScoreboardCtrl, coreMod, axi4Mod, lambdaGPUCoreAXI4] }

end LambdaGPU.HDL
