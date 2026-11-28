import LambdaHDL
import LambdaGPU.HDL.PipedTileCore

/-!
# Full SoC-Ready 4-Core GPU (`LambdaGPU.HDL.Mesh2x2SoC`)

A complete, drop-in, formally verified 4-core ML/Compute GPU SoC preserving
**10 true hierarchical submodules** through CIRCT `firtool`, Verilator, and Yosys:

- **`4 × PipedTileCore` (`u_core0..u_core3`)**: 4-stage pipelined Tile-Dataflow + SIMT GPU cores
  with 2-stage pipelined `W_MMA_BF16`/`W_MMA_I8`, 15× `syncBRAM`, and Direct 4×4 Hardware Tile NoC.
- **`4 × SplitToAXI4Bridge` (`u_axi0..u_axi3`)**: `lambda-hdl` v0.7 Z3-verified 128-bit AXI4 bridges.
- **`1 × AXI4Mux4` (`u_mux4`)**: `lambda-hdl` v0.7 Z3-verified 4→1 128-bit ARM AXI4 Interconnect
  with lossless ARM IHI 0022E §A5.3 `8b → 10b` ID widening (`axi4IdWiden_master_roundtrip`).
- **`1 × AXI4LiteCSR` (`u_csr`)**: `lambda-hdl` v0.7 Z3-verified 32-bit ARM AXI4-Lite Host Control
  & Telemetry CSR Slave (with auto-generated `gen/gpu_soc_csr.h`!).

External SoC ABI:
- **1 × ARM AMBA AXI4-Lite 32-bit Slave** (`s_axil_*`) — host launches kernels & reads perf counters.
- **1 × Unified ARM AMBA AXI4 128-bit Master** (`m_axi_*`, 10-bit ID) — all 4 cores share one DRAM bus.
- **55 live RTL `HAssert` invariants** checked simultaneously in hardware simulation!
-/

namespace LambdaGPU.HDL

open LambdaHDL HExpr LambdaHDL.Builder
open LambdaHDL.Protocols.AXI4 LambdaHDL.Protocols.AXI4Lite LambdaHDL.Protocols.AXI4Mux4

private def socCoreMod : HModule := pipedTileCore "PipedTileCore"
private def socAxi4Mod : HModule := splitToAXI4Bridge "SplitToAXI4Bridge"
private def socMux4Mod : HModule := axi4Mux4 "AXI4Mux4"
private def socCsrMod  : HModule := gpuAXI4LiteCSR "AXI4LiteCSR"

private def cOut (c : Nat) (p : String) (ty : HType) : HExpr ty := .ref ty s!"u_core{c}_{p}"
private def aOut (c : Nat) (p : String) (ty : HType) : HExpr ty := .ref ty s!"u_axi{c}_{p}"
private def mOut (p : String) (ty : HType) : HExpr ty := .ref ty s!"u_mux4_{p}"
private def csrOut (p : String) (ty : HType) : HExpr ty := .ref ty s!"u_csr_{p}"

def lambdaMesh2x2SoC : HModule :=
  buildModule "LambdaMesh2x2SoC" do
    -- Host IMEM programming port (broadcastable or per-core via 2-bit `imem_core_sel`)
    let imemWe      ← inputBit "imem_we"
    let imemCoreSel ← inputBV  "imem_core_sel" 2
    let imemWaddr   ← inputBV  "imem_waddr" 8
    let imemWdata   ← inputBV  "imem_wdata" 64

    -- Standard ARM AMBA AXI4-Lite 32-bit Host Control Slave (`s_axil_*`)
    let axilAwValid ← inputBit "s_axil_awvalid"
    let axilAwAddr  ← inputBV  "s_axil_awaddr" 12
    let axilWValid  ← inputBit "s_axil_wvalid"
    let axilWData   ← inputBV  "s_axil_wdata" 32
    let axilWStrb   ← inputBV  "s_axil_wstrb" 4
    let axilBReady  ← inputBit "s_axil_bready"
    let axilArValid ← inputBit "s_axil_arvalid"
    let axilArAddr  ← inputBV  "s_axil_araddr" 12
    let axilRReady  ← inputBit "s_axil_rready"

    -- Single Unified ARM AMBA AXI4 128-bit Shared DRAM Bus (`m_axi_*`, 10-bit widened ID)
    let mAwReady ← inputBit "m_axi_awready"
    let mWReady  ← inputBit "m_axi_wready"
    let mBValid  ← inputBit "m_axi_bvalid"
    let mBId     ← inputBV  "m_axi_bid" 10
    let mBResp   ← inputBV  "m_axi_bresp" 2
    let mArReady ← inputBit "m_axi_arready"
    let mRValid  ← inputBit "m_axi_rvalid"
    let mRId     ← inputBV  "m_axi_rid" 10
    let mRData   ← inputBV  "m_axi_rdata" 128
    let mRResp   ← inputBV  "m_axi_rresp" 2
    let mRLast   ← inputBit "m_axi_rlast"

    -- 1-cycle registered Direct 4×4 Hardware Tile NoC Router
    for d in [0:4] do
      let _ ← reg (ty := .bit)   s!"noc_r{d}_v" false
      let _ ← reg (ty := .bit)   s!"noc_r{d}_q" false
      let _ ← reg (ty := .bv 2)  s!"noc_r{d}_row" 0#2
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d0" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d1" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d2" 0#32
      let _ ← reg (ty := .bv 32) s!"noc_r{d}_d3" 0#32

    -- Aggregate status & performance wires feeding `u_csr`
    let allDoneW ← wire "all_done_w"
      (cOut 0 "done" .bit &&& cOut 1 "done" .bit &&& cOut 2 "done" .bit &&& cOut 3 "done" .bit)
    let totRetW  ← wire "tot_ret_w"
      (cOut 0 "perf_retired_out" (.bv 32) + cOut 1 "perf_retired_out" (.bv 32) +
       cOut 2 "perf_retired_out" (.bv 32) + cOut 3 "perf_retired_out" (.bv 32))
    let totMmaW  ← wire "tot_mma_w"
      (cOut 0 "perf_mma_out" (.bv 32) + cOut 1 "perf_mma_out" (.bv 32) +
       cOut 2 "perf_mma_out" (.bv 32) + cOut 3 "perf_mma_out" (.bv 32))

    -- 1. Instantiate Z3-verified AXI4-Lite Host Control & Telemetry CSR Slave (`u_csr`)
    let _ ← submod "u_csr" socCsrMod [
      { portName := "s_axil_awvalid", ty := .bit,   expr := axilAwValid },
      { portName := "s_axil_awaddr",  ty := .bv 12, expr := axilAwAddr },
      { portName := "s_axil_wvalid",  ty := .bit,   expr := axilWValid },
      { portName := "s_axil_wdata",   ty := .bv 32, expr := axilWData },
      { portName := "s_axil_wstrb",   ty := .bv 4,  expr := axilWStrb },
      { portName := "s_axil_bready",  ty := .bit,   expr := axilBReady },
      { portName := "s_axil_arvalid", ty := .bit,   expr := axilArValid },
      { portName := "s_axil_araddr",  ty := .bv 12, expr := axilArAddr },
      { portName := "s_axil_rready",  ty := .bit,   expr := axilRReady },
      { portName := "status_done_in", ty := .bv 32, expr := .mux allDoneW (.litBV 1#32) (.litBV 0#32) },
      { portName := "perf_cycles_in", ty := .bv 32, expr := cOut 0 "perf_cycles_out" (.bv 32) },
      { portName := "perf_retired_in",ty := .bv 32, expr := totRetW },
      { portName := "perf_mma_ops_in",ty := .bv 32, expr := totMmaW }
    ]

    let csrStart   := csrOut "ctrl_start_pulse" .bit
    let csrWMask   := csrOut "warp_mask_out" (.bv 32)
    let csrGridDim := HExpr.bvSlice (csrOut "grid_dim_out" (.bv 32)) 0 4

    -- 2. Instantiate 4 × `PipedTileCore` (`u_core0..u_core3`) + 4 × `SplitToAXI4Bridge` (`u_axi0..u_axi3`)
    for c in [0:4] do
      let cLit2 : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 c)
      let coreWMask := HExpr.bvSlice csrWMask (c * 4) 4
      let _ ← submod s!"u_core{c}" socCoreMod [
        { portName := "start_run",        ty := .bit,   expr := csrStart },
        { portName := "warp_enable_mask", ty := .bv 4,  expr := coreWMask },
        { portName := "core_id",          ty := .bv 4,  expr := .litBV (BitVec.ofNat 4 c) },
        { portName := "block_id",         ty := .bv 4,  expr := .litBV (BitVec.ofNat 4 c) },
        { portName := "grid_dim",         ty := .bv 4,  expr := csrGridDim },
        { portName := "imem_we",          ty := .bit,   expr := imemWe &&& (imemCoreSel === cLit2) },
        { portName := "imem_waddr",       ty := .bv 8,  expr := imemWaddr },
        { portName := "imem_wdata",       ty := .bv 64, expr := imemWdata },
        { portName := "ext_req_ready",    ty := .bit,   expr := aOut c "req_ready" .bit },
        { portName := "ext_resp_valid",   ty := .bit,   expr := aOut c "resp_valid" .bit },
        { portName := "ext_resp_tag",     ty := .bv 8,  expr := aOut c "resp_tag" (.bv 8) },
        { portName := "ext_resp_d0",      ty := .bv 32, expr := aOut c "resp_d0" (.bv 32) },
        { portName := "ext_resp_d1",      ty := .bv 32, expr := aOut c "resp_d1" (.bv 32) },
        { portName := "ext_resp_d2",      ty := .bv 32, expr := aOut c "resp_d2" (.bv 32) },
        { portName := "ext_resp_d3",      ty := .bv 32, expr := aOut c "resp_d3" (.bv 32) },
        { portName := "noc_rx_valid",     ty := .bit,   expr := bitRef s!"noc_r{c}_v" },
        { portName := "noc_rx_q",         ty := .bit,   expr := bitRef s!"noc_r{c}_q" },
        { portName := "noc_rx_row",       ty := .bv 2,  expr := bvRef 2 s!"noc_r{c}_row" },
        { portName := "noc_rx_d0",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d0" },
        { portName := "noc_rx_d1",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d1" },
        { portName := "noc_rx_d2",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d2" },
        { portName := "noc_rx_d3",        ty := .bv 32, expr := bvRef 32 s!"noc_r{c}_d3" },
        { portName := "noc_tx_ready",     ty := .bit,   expr := .litBit true }
      ]

      let _ ← submod s!"u_axi{c}" socAxi4Mod [
        { portName := "req_valid",     ty := .bit,    expr := cOut c "ext_req_valid" .bit },
        { portName := "req_we",        ty := .bit,    expr := cOut c "ext_req_we" .bit },
        { portName := "req_burst",     ty := .bit,    expr := cOut c "ext_req_burst" .bit },
        { portName := "req_addr",      ty := .bv 16,  expr := cOut c "ext_req_addr" (.bv 16) },
        { portName := "req_tag",       ty := .bv 8,   expr := cOut c "ext_req_tag" (.bv 8) },
        { portName := "req_wmask",     ty := .bv 4,   expr := cOut c "ext_req_wmask" (.bv 4) },
        { portName := "req_wdata0",    ty := .bv 32,  expr := cOut c "ext_req_wdata0" (.bv 32) },
        { portName := "req_wdata1",    ty := .bv 32,  expr := cOut c "ext_req_wdata1" (.bv 32) },
        { portName := "req_wdata2",    ty := .bv 32,  expr := cOut c "ext_req_wdata2" (.bv 32) },
        { portName := "req_wdata3",    ty := .bv 32,  expr := cOut c "ext_req_wdata3" (.bv 32) },
        { portName := "m_axi_awready", ty := .bit,    expr := mOut s!"m{c}_axi_awready" .bit },
        { portName := "m_axi_wready",  ty := .bit,    expr := mOut s!"m{c}_axi_wready" .bit },
        { portName := "m_axi_bvalid",  ty := .bit,    expr := mOut s!"m{c}_axi_bvalid" .bit },
        { portName := "m_axi_bid",     ty := .bv 8,   expr := mOut s!"m{c}_axi_bid" (.bv 8) },
        { portName := "m_axi_bresp",   ty := .bv 2,   expr := mOut s!"m{c}_axi_bresp" (.bv 2) },
        { portName := "m_axi_arready", ty := .bit,    expr := mOut s!"m{c}_axi_arready" .bit },
        { portName := "m_axi_rvalid",  ty := .bit,    expr := mOut s!"m{c}_axi_rvalid" .bit },
        { portName := "m_axi_rid",     ty := .bv 8,   expr := mOut s!"m{c}_axi_rid" (.bv 8) },
        { portName := "m_axi_rdata",   ty := .bv 128, expr := mOut s!"m{c}_axi_rdata" (.bv 128) },
        { portName := "m_axi_rresp",   ty := .bv 2,   expr := mOut s!"m{c}_axi_rresp" (.bv 2) },
        { portName := "m_axi_rlast",   ty := .bit,    expr := mOut s!"m{c}_axi_rlast" .bit }
      ]

    -- 3. Instantiate Z3-verified 4-to-1 128-bit ARM AXI4 Interconnect (`u_mux4`)
    let mut muxInWires : List SubInputWire := []
    for c in [0:4] do
      muxInWires := muxInWires ++ [
        { portName := s!"m{c}_axi_awvalid", ty := .bit,    expr := aOut c "m_axi_awvalid" .bit },
        { portName := s!"m{c}_axi_awid",    ty := .bv 8,   expr := aOut c "m_axi_awid" (.bv 8) },
        { portName := s!"m{c}_axi_awaddr",  ty := .bv 32,  expr := aOut c "m_axi_awaddr" (.bv 32) },
        { portName := s!"m{c}_axi_wvalid",  ty := .bit,    expr := aOut c "m_axi_wvalid" .bit },
        { portName := s!"m{c}_axi_wdata",   ty := .bv 128, expr := aOut c "m_axi_wdata" (.bv 128) },
        { portName := s!"m{c}_axi_wstrb",   ty := .bv 16,  expr := aOut c "m_axi_wstrb" (.bv 16) },
        { portName := s!"m{c}_axi_bready",  ty := .bit,    expr := aOut c "m_axi_bready" .bit },
        { portName := s!"m{c}_axi_arvalid", ty := .bit,    expr := aOut c "m_axi_arvalid" .bit },
        { portName := s!"m{c}_axi_arid",    ty := .bv 8,   expr := aOut c "m_axi_arid" (.bv 8) },
        { portName := s!"m{c}_axi_araddr",  ty := .bv 32,  expr := aOut c "m_axi_araddr" (.bv 32) },
        { portName := s!"m{c}_axi_arlen",   ty := .bv 8,   expr := aOut c "m_axi_arlen" (.bv 8) },
        { portName := s!"m{c}_axi_rready",  ty := .bit,    expr := aOut c "m_axi_rready" .bit }
      ]
    muxInWires := muxInWires ++ [
      { portName := "s_axi_awready", ty := .bit,    expr := mAwReady },
      { portName := "s_axi_wready",  ty := .bit,    expr := mWReady },
      { portName := "s_axi_bvalid",  ty := .bit,    expr := mBValid },
      { portName := "s_axi_bid",     ty := .bv 10,  expr := mBId },
      { portName := "s_axi_bresp",   ty := .bv 2,   expr := mBResp },
      { portName := "s_axi_arready", ty := .bit,    expr := mArReady },
      { portName := "s_axi_rvalid",  ty := .bit,    expr := mRValid },
      { portName := "s_axi_rid",     ty := .bv 10,  expr := mRId },
      { portName := "s_axi_rdata",   ty := .bv 128, expr := mRData },
      { portName := "s_axi_rresp",   ty := .bv 2,   expr := mRResp },
      { portName := "s_axi_rlast",   ty := .bit,    expr := mRLast }
    ]
    let _ ← submod "u_mux4" socMux4Mod muxInWires

    -- Direct 4×4 Registered Hardware Tile NoC Switch (zero DRAM spill between cores!)
    for d in [0:4] do
      let dBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 d)
      let matchSrc (s : Nat) : HExpr .bit :=
        cOut s "noc_tx_valid" .bit &&& (cOut s "noc_tx_dst_core" (.bv 2) === dBV)
      let anyM := matchSrc 0 ||| matchSrc 1 ||| matchSrc 2 ||| matchSrc 3
      let selQ := priorityMux [
        (matchSrc 0, cOut 0 "noc_tx_dst_q" .bit),
        (matchSrc 1, cOut 1 "noc_tx_dst_q" .bit),
        (matchSrc 2, cOut 2 "noc_tx_dst_q" .bit)
      ] (cOut 3 "noc_tx_dst_q" .bit)
      let selRow := priorityMux [
        (matchSrc 0, cOut 0 "noc_tx_row" (.bv 2)),
        (matchSrc 1, cOut 1 "noc_tx_row" (.bv 2)),
        (matchSrc 2, cOut 2 "noc_tx_row" (.bv 2))
      ] (cOut 3 "noc_tx_row" (.bv 2))
      let selWord (p : String) : HExpr (.bv 32) := priorityMux [
        (matchSrc 0, cOut 0 p (.bv 32)),
        (matchSrc 1, cOut 1 p (.bv 32)),
        (matchSrc 2, cOut 2 p (.bv 32))
      ] (cOut 3 p (.bv 32))
      alwaysRule s!"rule_soc_noc_c{d}" do
        assign (⟨s!"noc_r{d}_v"⟩ : RegRef .bit) anyM
        assign (⟨s!"noc_r{d}_q"⟩ : RegRef .bit) selQ
        assign (⟨s!"noc_r{d}_row"⟩ : RegRef (.bv 2)) selRow
        assign (⟨s!"noc_r{d}_d0"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d0")
        assign (⟨s!"noc_r{d}_d1"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d1")
        assign (⟨s!"noc_r{d}_d2"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d2")
        assign (⟨s!"noc_r{d}_d3"⟩ : RegRef (.bv 32)) (selWord "noc_tx_d3")

    -- AXI4-Lite Slave outputs
    output "s_axil_awready" (csrOut "s_axil_awready" .bit)
    output "s_axil_wready"  (csrOut "s_axil_wready" .bit)
    output "s_axil_bvalid"  (csrOut "s_axil_bvalid" .bit)
    output "s_axil_bresp"   (csrOut "s_axil_bresp" (.bv 2))
    output "s_axil_arready" (csrOut "s_axil_arready" .bit)
    output "s_axil_rvalid"  (csrOut "s_axil_rvalid" .bit)
    output "s_axil_rdata"   (csrOut "s_axil_rdata" (.bv 32))
    output "s_axil_rresp"   (csrOut "s_axil_rresp" (.bv 2))

    -- Unified 128-bit ARM AXI4 Master outputs
    output "m_axi_awvalid" (mOut "s_axi_awvalid" .bit)
    output "m_axi_awid"    (mOut "s_axi_awid" (.bv 10))
    output "m_axi_awaddr"  (mOut "s_axi_awaddr" (.bv 32))
    output "m_axi_awlen"   (mOut "s_axi_awlen" (.bv 8))
    output "m_axi_awsize"  (mOut "s_axi_awsize" (.bv 3))
    output "m_axi_awburst" (mOut "s_axi_awburst" (.bv 2))
    output "m_axi_wvalid"  (mOut "s_axi_wvalid" .bit)
    output "m_axi_wdata"   (mOut "s_axi_wdata" (.bv 128))
    output "m_axi_wstrb"   (mOut "s_axi_wstrb" (.bv 16))
    output "m_axi_wlast"   (mOut "s_axi_wlast" .bit)
    output "m_axi_bready"  (mOut "s_axi_bready" .bit)
    output "m_axi_arvalid" (mOut "s_axi_arvalid" .bit)
    output "m_axi_arid"    (mOut "s_axi_arid" (.bv 10))
    output "m_axi_araddr"  (mOut "s_axi_araddr" (.bv 32))
    output "m_axi_arlen"   (mOut "s_axi_arlen" (.bv 8))
    output "m_axi_arsize"  (mOut "s_axi_arsize" (.bv 3))
    output "m_axi_arburst" (mOut "s_axi_arburst" (.bv 2))
    output "m_axi_rready"  (mOut "s_axi_rready" .bit)

def lambdaMesh2x2SoCDesign : HDesign :=
  { top := "LambdaMesh2x2SoC",
    modules := [tileScoreboardCtrl, socCoreMod, socAxi4Mod, socMux4Mod, socCsrMod, lambdaMesh2x2SoC] }

end LambdaGPU.HDL
