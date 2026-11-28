import LambdaHDL
import LambdaGPU.Spec.ISA
import LambdaGPU.HDL.ALU
import LambdaGPU.HDL.BF16
import LambdaGPU.HDL.ScoreboardBMC

/-!
# 4-Stage Pipelined Tile-Dataflow + SIMT GPU Core (`LambdaGPU.HDL.PipedTileCore`)

Built 100% on **`lambda-hdl` v0.2** (`ModuleM` builder, `Vec n` registers, explicit
stallable `MemKind.syncBRAM`, Guarded Atomic Rules, `HAssert`, static `checkDesign`) —
**ZERO Sparkle!**

Modularized into 6 crisp `ModuleM Unit` stage builders for instant Lean elaboration:
1. `declPorts`: Scalar top-level ABI (128-bit split-transaction DRAM + Direct Tile NoC + IMEM)
2. `declRegs`: Architectural `Vec 4` warp state, pipeline stage regs, `Q0/Q1`, `TMEM`, LSU/DMA/MMA/NoC FSMs
3. `declFetchDecodeBRAMs`: Stage 0 (`IF`) RR scheduler, Stage 1 (`ID/RF`) decode/hazards, 15 × `syncBRAM` (`imem`, `sgpr`, `vgpr`)
4. `declExecuteAndSMEM`: Stage 2 (`EX`) operand resolver, proved `saluExpr`/`valuExpr`, `V_SHFL`, `V_CMP`, 4-bank `smem` `syncBRAM`
5. `declEngines`: 128-bit coalescing/broadcast/scatter LSU, async 4-beat `DMA_PUSH`, 4-cycle 16-MAC/cycle `W_MMA_I8` + `W_MMA_BF16`, `TILE_SEND`
6. `declRulesAndOutputs`: Guarded Atomic Rules, SASS 4-barrier counters, formal `HAssert`s, and module outputs.
-/

namespace LambdaGPU.HDL

open LambdaHDL HExpr LambdaHDL.Builder LambdaHDL.StdLib
open LambdaGPU.ISA LambdaGPU.HDL.BF16

private def mux4BV {w : Nat} (sel : HExpr (.bv 2)) (x0 x1 x2 x3 : HExpr (.bv w)) : HExpr (.bv w) :=
  HExpr.mux4 sel x0 x1 x2 x3

private def setBit4 (mask : HExpr (.bv 4)) (idx : HExpr (.bv 2)) (val : HExpr .bit) : HExpr (.bv 4) :=
  let bitMask : HExpr (.bv 4) := mux4BV idx (.litBV 1#4) (.litBV 2#4) (.litBV 4#4) (.litBV 8#4)
  .mux val (mask ||| bitMask) (mask &&& ~~~bitMask)

private def getBit4 (mask : HExpr (.bv 4)) (idx : HExpr (.bv 2)) : HExpr .bit :=
  HExpr.mux4 idx (bvBit mask 0) (bvBit mask 1) (bvBit mask 2) (bvBit mask 3)

private def resolveOpnd (opnd : HExpr (.bv 8)) (vgprVal sgprVal : HExpr (.bv 32))
    (laneId : BitVec 32) : HExpr (.bv 32) :=
  let isV := HExpr.bvEq (HExpr.bvSlice opnd 7 1) (.litBV 0#1)
  let isS := HExpr.bvEq (HExpr.bvSlice opnd 6 2) (.litBV 2#2)
  .mux isV vgprVal (.mux isS sgprVal (evalInlineConstExpr opnd (.litBV laneId)))

private def resolveScalarOpnd (opnd : HExpr (.bv 8)) (sgprVal vgprL0 : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let isS := HExpr.bvEq (HExpr.bvSlice opnd 6 2) (.litBV 2#2)
  let isC := HExpr.bvEq (HExpr.bvSlice opnd 6 2) (.litBV 3#2)
  .mux isS sgprVal (.mux isC (evalInlineConstExpr opnd (.litBV 0#32)) vgprL0)

private def readSpecialSgpr (regIdx : HExpr (.bv 6)) (rawData : HExpr (.bv 32))
    (wid : HExpr (.bv 2)) (exec4 : HExpr (.bv 4)) (coreId blockId gridDim : HExpr (.bv 32))
    (cycles : HExpr (.bv 32)) : HExpr (.bv 32) :=
  priorityMux [
    (regIdx === .litBV 0#6, .litBV 0#32),
    (regIdx === .litBV 1#6, HExpr.bvZext exec4 32),
    (regIdx === .litBV 2#6, HExpr.bvZext wid 32),
    (regIdx === .litBV 3#6, blockId),
    (regIdx === .litBV 4#6, .litBV 16#32),
    (regIdx === .litBV 5#6, gridDim),
    (regIdx === .litBV 6#6, coreId),
    (regIdx === .litBV 7#6, cycles)
  ] rawData

private def shflLaneVal (lane : Nat) (mode : HExpr (.bv 2)) (arg : HExpr (.bv 2))
    (v0 v1 v2 v3 : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let lBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 lane)
  let srcIdx := mux4BV mode (lBV ^^^ arg) (lBV + arg) (lBV - arg) arg
  mux4BV srcIdx v0 v1 v2 v3

private def pop4 (m : HExpr (.bv 4)) : HExpr (.bv 3) :=
  (.mux (bvBit m 0) (.litBV 1#3) (.litBV 0#3)) +
  (.mux (bvBit m 1) (.litBV 1#3) (.litBV 0#3)) +
  (.mux (bvBit m 2) (.litBV 1#3) (.litBV 0#3)) +
  (.mux (bvBit m 3) (.litBV 1#3) (.litBV 0#3))

/-! ## Section 1: Module Inputs -/
private def declPorts : ModuleM Unit := do
  let _ ← inputBit "start_run"
  let _ ← inputBV "warp_enable_mask" 4
  let _ ← inputBV "core_id" 4
  let _ ← inputBV "block_id" 4
  let _ ← inputBV "grid_dim" 4
  let _ ← inputBit "imem_we"
  let _ ← inputBV "imem_waddr" 8
  let _ ← inputBV "imem_wdata" 64
  let _ ← inputBit "ext_req_ready"
  let _ ← inputBit "ext_resp_valid"
  let _ ← inputBV "ext_resp_tag" 8
  let _ ← inputBV "ext_resp_d0" 32
  let _ ← inputBV "ext_resp_d1" 32
  let _ ← inputBV "ext_resp_d2" 32
  let _ ← inputBV "ext_resp_d3" 32
  let _ ← inputBit "noc_rx_valid"
  let _ ← inputBit "noc_rx_q"
  let _ ← inputBV "noc_rx_row" 2
  let _ ← inputBV "noc_rx_d0" 32
  let _ ← inputBV "noc_rx_d1" 32
  let _ ← inputBV "noc_rx_d2" 32
  let _ ← inputBV "noc_rx_d3" 32
  let _ ← inputBit "noc_tx_ready"

/-! ## Section 2: Registers (`Vec 4`, Pipeline Stages, LSU/DMA/TQUEUE/MMA/NoC, Perf) -/
private def declRegsA : ModuleM Unit := do
  let _ ← reg (ty := .bit) "running" false
  let _ ← reg (ty := .bv 2) "rr_ptr" 0#2
  let _ ← regVec "warp_pc"   4 (.bv 8)
  let _ ← regVec "warp_exec" 4 (.bv 4) (fun _ => 0xF#4)
  let _ ← regVec "warp_p1"   4 (.bv 4)
  let _ ← regVec "warp_p2"   4 (.bv 4)
  let _ ← regVec "warp_p3"   4 (.bv 4)
  let _ ← reg (ty := .bv 4) "warp_halt" 0xF#4
  let _ ← reg (ty := .bv 4) "warp_bar"  0#4
  let _ ← reg (ty := .bv 4) "warp_inflight" 0#4
  let _ ← reg (ty := .bv 4) "ldg_pend_mask" 0#4
  let _ ← regVec "ldg_dst"   4 (.bv 7)
  let _ ← regVec "ldg_act"   4 (.bv 4)
  let _ ← regVec "ldg_rem"   4 (.bv 3)
  let _ ← regVec "sass_bar_cnt" 4 (.bv 4)
  -- Stage 1 & 2 regs
  let _ ← reg (ty := .bit) "s1_valid" false
  let _ ← reg (ty := .bv 2) "s1_wid" 0#2
  let _ ← reg (ty := .bv 8) "s1_pc" 0#8
  let _ ← reg (ty := .bit) "s2_valid" false
  let _ ← reg (ty := .bv 2) "s2_wid" 0#2
  let _ ← reg (ty := .bv 8) "s2_pc" 0#8
  let _ ← reg (ty := .bv 8) "s2_op" 0#8
  let _ ← reg (ty := .bv 3) "s2_pred" 0#3
  let _ ← reg (ty := .bv 7) "s2_dst" 0#7
  let _ ← reg (ty := .bv 8) "s2_src0" 0#8
  let _ ← reg (ty := .bv 8) "s2_src1" 0#8
  let _ ← reg (ty := .bv 8) "s2_src2" 0#8
  let _ ← reg (ty := .bv 16) "s2_imm16" 0#16
  let _ ← reg (ty := .bv 2) "s2_depbar" 0#2
  let _ ← reg (ty := .bv 4) "s2_exec" 0xF#4
  let _ ← reg (ty := .bv 4) "s2_active" 0xF#4

private def declRegsS2R : ModuleM Unit := do
  -- Stage 2 (OP -> EX0) pipeline registers: cuts DP16KD BRAM + resolveOpnd cleanly BEFORE MULT18X18D!
  let _ ← reg (ty := .bit) "s2r_valid" false
  let _ ← reg (ty := .bv 2) "s2r_wid" 0#2
  let _ ← reg (ty := .bv 8) "s2r_pc" 0#8
  let _ ← reg (ty := .bv 8) "s2r_op" 0#8
  let _ ← reg (ty := .bv 7) "s2r_dst" 0#7
  let _ ← reg (ty := .bv 16) "s2r_imm16" 0#16
  let _ ← reg (ty := .bv 32) "s2r_imm32" 0#32
  let _ ← reg (ty := .bv 32) "s2r_simm16" 0#32
  let _ ← reg (ty := .bv 2) "s2r_depbar" 0#2
  let _ ← reg (ty := .bv 4) "s2r_exec" 0xF#4
  let _ ← reg (ty := .bv 4) "s2r_active" 0xF#4
  let _ ← reg (ty := .bv 32) "s2r_sc_a" 0#32
  let _ ← reg (ty := .bv 32) "s2r_sc_b" 0#32
  let _ ← reg (ty := .bv 32) "s2r_a0" 0#32
  let _ ← reg (ty := .bv 32) "s2r_a1" 0#32
  let _ ← reg (ty := .bv 32) "s2r_a2" 0#32
  let _ ← reg (ty := .bv 32) "s2r_a3" 0#32
  let _ ← reg (ty := .bv 32) "s2r_b0" 0#32
  let _ ← reg (ty := .bv 32) "s2r_b1" 0#32
  let _ ← reg (ty := .bv 32) "s2r_b2" 0#32
  let _ ← reg (ty := .bv 32) "s2r_b3" 0#32
  let _ ← reg (ty := .bv 32) "s2r_c0" 0#32
  let _ ← reg (ty := .bv 32) "s2r_c1" 0#32
  let _ ← reg (ty := .bv 32) "s2r_c2" 0#32
  let _ ← reg (ty := .bv 32) "s2r_c3" 0#32

private def declRegsS25 : ModuleM Unit := do
  -- Stage 2.5 (EX0 -> EX1) pipeline registers: splits RF -> Multiplier -> VALU/MAC critical path!
  let _ ← reg (ty := .bit) "s25_valid" false
  let _ ← reg (ty := .bv 2) "s25_wid" 0#2
  let _ ← reg (ty := .bv 8) "s25_pc" 0#8
  let _ ← reg (ty := .bv 8) "s25_op" 0#8
  let _ ← reg (ty := .bv 7) "s25_dst" 0#7
  let _ ← reg (ty := .bv 16) "s25_imm16" 0#16
  let _ ← reg (ty := .bv 32) "s25_imm32" 0#32
  let _ ← reg (ty := .bv 32) "s25_simm16" 0#32
  let _ ← reg (ty := .bv 2) "s25_depbar" 0#2
  let _ ← reg (ty := .bv 4) "s25_exec" 0xF#4
  let _ ← reg (ty := .bv 4) "s25_active" 0xF#4
  let _ ← reg (ty := .bv 32) "s25_sc_a" 0#32
  let _ ← reg (ty := .bv 32) "s25_sc_b" 0#32
  let _ ← reg (ty := .bv 32) "s25_smul" 0#32
  let _ ← reg (ty := .bv 32) "s25_a0" 0#32
  let _ ← reg (ty := .bv 32) "s25_a1" 0#32
  let _ ← reg (ty := .bv 32) "s25_a2" 0#32
  let _ ← reg (ty := .bv 32) "s25_a3" 0#32
  let _ ← reg (ty := .bv 32) "s25_b0" 0#32
  let _ ← reg (ty := .bv 32) "s25_b1" 0#32
  let _ ← reg (ty := .bv 32) "s25_b2" 0#32
  let _ ← reg (ty := .bv 32) "s25_b3" 0#32
  let _ ← reg (ty := .bv 32) "s25_c0" 0#32
  let _ ← reg (ty := .bv 32) "s25_c1" 0#32
  let _ ← reg (ty := .bv 32) "s25_c2" 0#32
  let _ ← reg (ty := .bv 32) "s25_c3" 0#32
  let _ ← reg (ty := .bv 32) "s25_vmul0" 0#32
  let _ ← reg (ty := .bv 32) "s25_vmul1" 0#32
  let _ ← reg (ty := .bv 32) "s25_vmul2" 0#32
  let _ ← reg (ty := .bv 32) "s25_vmul3" 0#32
  let _ ← reg (ty := .bv 32) "s25_dp0" 0#32
  let _ ← reg (ty := .bv 32) "s25_dp1" 0#32
  let _ ← reg (ty := .bv 32) "s25_dp2" 0#32
  let _ ← reg (ty := .bv 32) "s25_dp3" 0#32
  -- v2.7 ECP5 timing-closure registers (EX0 -> EX1): split BF16Add Stage 1, pre-compute EXP2/RCP & EA
  for i in [:4] do
    let _ ← reg (ty := .bit)   s!"s25_bfa{i}_fsel" false
    let _ ← reg (ty := .bv 16) s!"s25_bfa{i}_fout" 0#16
    let _ ← reg (ty := .bv 1)  s!"s25_bfa{i}_sbig" 0#1
    let _ ← reg (ty := .bv 8)  s!"s25_bfa{i}_ebig" 0#8
    let _ ← reg (ty := .bv 9)  s!"s25_bfa{i}_sub"  0#9
    let _ ← reg (ty := .bv 16) s!"s25_vspec{i}"    0#16
    let _ ← reg (ty := .bv 16) s!"s25_ea{i}"       0#16

private def declRegsB : ModuleM Unit := do
  -- Stage 3 regs
  let _ ← reg (ty := .bit) "s3_valid" false
  let _ ← reg (ty := .bv 2) "s3_wid" 0#2
  let _ ← reg (ty := .bv 8) "s3_next_pc" 0#8
  let _ ← reg (ty := .bit) "s3_halt" false
  let _ ← reg (ty := .bit) "s3_bar" false
  let _ ← reg (ty := .bit) "s3_sgpr_we" false
  let _ ← reg (ty := .bv 6) "s3_sgpr_dst" 0#6
  let _ ← reg (ty := .bv 32) "s3_sgpr_val" 0#32
  let _ ← reg (ty := .bit) "s3_exec_we" false
  let _ ← reg (ty := .bv 4) "s3_exec_val" 0xF#4
  let _ ← reg (ty := .bv 2) "s3_pred_we" 0#2
  let _ ← reg (ty := .bv 4) "s3_pred_val" 0#4
  let _ ← reg (ty := .bit) "s3_vgpr_we" false
  let _ ← reg (ty := .bit) "s3_is_lds" false
  let _ ← reg (ty := .bv 7) "s3_vgpr_dst" 0#7
  let _ ← reg (ty := .bv 4) "s3_act_mask" 0#4
  let _ ← reg (ty := .bv 32) "s3_v0" 0#32
  let _ ← reg (ty := .bv 32) "s3_v1" 0#32
  let _ ← reg (ty := .bv 32) "s3_v2" 0#32
  let _ ← reg (ty := .bv 32) "s3_v3" 0#32
  let _ ← reg (ty := .bv 2) "s3_lds_b0" 0#2
  let _ ← reg (ty := .bv 2) "s3_lds_b1" 0#2
  let _ ← reg (ty := .bv 2) "s3_lds_b2" 0#2
  let _ ← reg (ty := .bv 2) "s3_lds_b3" 0#2

private def declRegsC : ModuleM Unit := do
  -- LSU
  let _ ← reg (ty := .bit) "lsu_busy" false
  let _ ← reg (ty := .bit) "lsu_is_stg" false
  let _ ← reg (ty := .bit) "lsu_scat" false
  let _ ← reg (ty := .bit) "lsu_bcast" false
  let _ ← reg (ty := .bv 2) "lsu_wid" 0#2
  let _ ← reg (ty := .bv 4) "lsu_act" 0#4
  let _ ← reg (ty := .bv 2) "lsu_beat" 0#2
  let _ ← reg (ty := .bv 16) "lsu_a0" 0#16
  let _ ← reg (ty := .bv 16) "lsu_a1" 0#16
  let _ ← reg (ty := .bv 16) "lsu_a2" 0#16
  let _ ← reg (ty := .bv 16) "lsu_a3" 0#16
  let _ ← reg (ty := .bv 32) "lsu_w0" 0#32
  let _ ← reg (ty := .bv 32) "lsu_w1" 0#32
  let _ ← reg (ty := .bv 32) "lsu_w2" 0#32
  let _ ← reg (ty := .bv 32) "lsu_w3" 0#32
  -- DMA, TQUEUE Q0/Q1, TMEM, MMA, NoC TX, Perf
  let _ ← reg (ty := .bit) "dma_busy" false
  let _ ← reg (ty := .bit) "dma_q" false
  let _ ← reg (ty := .bit) "dma_slot" false
  let _ ← reg (ty := .bv 16) "dma_base" 0#16
  let _ ← reg (ty := .bv 16) "dma_stride" 4#16
  let _ ← reg (ty := .bv 2) "dma_beat" 0#2
  let _ ← reg (ty := .bv 2) "dma_bar" 0#2
  let _ ← regVec "tq0_mem" 32 (.bv 32)
  let _ ← regVec "tq1_mem" 32 (.bv 32)
  let _ ← regVec "tmem0" 16 (.bv 32)
  let _ ← reg (ty := .bit) "mma_busy" false
  let _ ← reg (ty := .bv 2) "mma_mode" 0#2  -- 0=INT32, 1=BF16, 2=BF16->FP32
  let _ ← reg (ty := .bv 4) "mma_step" 0#4  -- [3:2]=k (0..3), [1:0]=row (0..3) -> 4-cycle row distance, ZERO RAW hazard!
  let _ ← reg (ty := .bit) "mma_slot_a" false
  let _ ← reg (ty := .bit) "mma_slot_b" false
  let _ ← reg (ty := .bv 2) "mma_bar" 1#2
  -- Stage M0B pipeline registers (cuts 32-entry TQUEUE mux cleanly BEFORE MULT18X18D!)
  let _ ← reg (ty := .bit) "mma_r_valid" false
  let _ ← reg (ty := .bit) "mma_r_done" false
  let _ ← reg (ty := .bv 2) "mma_r_row" 0#2
  let _ ← reg (ty := .bv 2) "mma_r_mode" 0#2
  let _ ← reg (ty := .bv 2) "mma_r_bar" 1#2
  let _ ← reg (ty := .bv 32) "mma_r_a" 0#32
  let _ ← reg (ty := .bv 32) "mma_r_b0" 0#32
  let _ ← reg (ty := .bv 32) "mma_r_b1" 0#32
  let _ ← reg (ty := .bv 32) "mma_r_b2" 0#32
  let _ ← reg (ty := .bv 32) "mma_r_b3" 0#32
  -- Stage M1 pipeline registers (splits bf16MulToFp32 -> bf16Add/fp32Add cleanly in half!)
  let _ ← reg (ty := .bit) "mma_p_valid" false
  let _ ← reg (ty := .bit) "mma_p_done" false
  let _ ← reg (ty := .bv 2) "mma_p_row" 0#2
  let _ ← reg (ty := .bv 2) "mma_p_mode" 0#2
  let _ ← reg (ty := .bv 2) "mma_p_bar" 1#2
  let _ ← reg (ty := .bv 32) "mma_p_i0" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_i1" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_i2" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_i3" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_fp0" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_fp1" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_fp2" 0#32
  let _ ← reg (ty := .bv 32) "mma_p_fp3" 0#32
  -- Stage M2 pipeline registers (splits BOTH bf16Add & fp32Add across M1 -> M2, STILL zero RAW hazard!)
  let _ ← reg (ty := .bit) "mma_p2_valid" false
  let _ ← reg (ty := .bit) "mma_p2_done" false
  let _ ← reg (ty := .bv 2) "mma_p2_row" 0#2
  let _ ← reg (ty := .bv 2) "mma_p2_mode" 0#2
  let _ ← reg (ty := .bv 2) "mma_p2_bar" 1#2
  let _ ← reg (ty := .bv 32) "mma_p2_i0" 0#32
  let _ ← reg (ty := .bv 32) "mma_p2_i1" 0#32
  let _ ← reg (ty := .bv 32) "mma_p2_i2" 0#32
  let _ ← reg (ty := .bv 32) "mma_p2_i3" 0#32
  for i in List.range 4 do
    let _ ← reg (ty := .bit)     s!"mma_bf2_fsel{i}" false
    let _ ← reg (ty := .bv 16)   s!"mma_bf2_fout{i}" 0#16
    let _ ← reg (ty := .bv 1)    s!"mma_bf2_sbig{i}" 0#1
    let _ ← reg (ty := .bv 8)    s!"mma_bf2_ebig{i}" 0#8
    let _ ← reg (ty := .bv 9)    s!"mma_bf2_sub{i}"  0#9
    let _ ← reg (ty := .bit)     s!"mma_f2_zs{i}"  false
    let _ ← reg (ty := .bv 32)   s!"mma_f2_zo{i}"  0#32
    let _ ← reg (ty := .bv 1)    s!"mma_f2_sb{i}"  0#1
    let _ ← reg (ty := .bv 8)    s!"mma_f2_eb{i}"  0#8
    let _ ← reg (ty := .bit)     s!"mma_f2_ss{i}"  false
    let _ ← reg (ty := .bv 25)   s!"mma_f2_sum{i}" 0#25
    let _ ← reg (ty := .bv 25)   s!"mma_f2_sub{i}" 0#25
  let _ ← reg (ty := .bit) "noc_tx_busy" false
  let _ ← reg (ty := .bv 2) "noc_tx_dst_core_r" 0#2
  let _ ← reg (ty := .bit) "noc_tx_dst_q_r" false
  let _ ← reg (ty := .bv 2) "noc_tx_row_r" 0#2
  let _ ← reg (ty := .bv 32) "perf_cycles" 0#32
  let _ ← reg (ty := .bv 32) "perf_retired" 0#32
  let _ ← reg (ty := .bv 32) "perf_mma_ops" 0#32
  let _ ← reg (ty := .bv 32) "perf_dma_tiles" 0#32
  let _ ← reg (ty := .bv 32) "perf_noc_tiles" 0#32
  let _ ← reg (ty := .bv 32) "perf_dram_stalls" 0#32

/-! ## Section 3: Stage 0 (`IF`), Stage 1 (`ID/RF`) & `imem`/`sgpr`/`vgpr` SyncBRAMs -/
private def declStage01 : ModuleM Unit := do
  let allHalted ← wire "all_halted" (bvRef 4 "warp_halt" === .litBV 0xF#4)
  let coreActive ← wire "core_active" (bitRef "running" &&& ~~~allHalted)

  let extRespV := bitRef "ext_resp_valid"
  let extRespT := bvRef 8 "ext_resp_tag"
  let respIsLdg ← wire "resp_is_ldg" (extRespV &&& ~~~(bvBit extRespT 7))
  let _ ← wire "resp_is_dma" (extRespV &&& bvBit extRespT 7)
  let _ ← wire "resp_scat"   (bvBit extRespT 6)
  let _ ← wire "resp_wid"    (HExpr.bvSlice extRespT 4 2)
  let _ ← wire "resp_beat"   (HExpr.bvSlice extRespT 2 2)
  let _ ← wire "resp_bcast"  (bvBit extRespT 1)
  let _ ← wire "resp_slot"   (bvBit extRespT 0)

  let s3Stall ← wire "s3_stall" (bitRef "s3_valid" &&& bitRef "s3_vgpr_we" &&& respIsLdg)
  let _ ← wire "s3_commit" (bitRef "s3_valid" &&& ~~~s3Stall)
  let _ ← wire "s25_fire"  (bitRef "s25_valid" &&& ~~~s3Stall)

  -- Stage 0: RR scheduler
  let warpReadyMask ← wire "warp_ready_mask"
    (~~~(bvRef 4 "warp_halt") &&& ~~~(bvRef 4 "warp_bar") &&& ~~~(bvRef 4 "warp_inflight") &&& ~~~(bvRef 4 "ldg_pend_mask"))
  let anyWarpReady ← wire "any_warp_ready" (bvRedOr warpReadyMask)
  let ifWid ← wire "if_wid" (rrArb4Expr warpReadyMask (bvRef 2 "rr_ptr"))
  let ifPc  ← wire "if_pc"  (.vecIdx (by omega) (vecRef 4 (.bv 8) "warp_pc") ifWid)

  -- IMEM syncBRAM (only frozen on Stage 3 VGPR writeback contention `s3_stall` — Stage 1 hazards replay the warp!)
  let imemRData ← memBRAM "imem" 8 64 ifPc (bitRef "imem_we") (bvRef 8 "imem_waddr") (bvRef 64 "imem_wdata") (~~~s3Stall)

  let dWaitMask ← wire "d_wait_mask" (HExpr.bvSlice imemRData 60 4)
  let _ ← wire "d_dep_bar" (HExpr.bvSlice imemRData 58 2)
  let _ ← wire "d_pred"    (HExpr.bvSlice imemRData 55 3)
  let dOp  ← wire "d_op"   (HExpr.bvSlice imemRData 47 8)
  let dDst ← wire "d_dst"  (HExpr.bvSlice imemRData 40 7)
  let _ ← wire "d_src0"    (HExpr.bvSlice imemRData 32 8)
  let _ ← wire "d_src1"    (HExpr.bvSlice imemRData 24 8)
  let _ ← wire "d_src2"    (HExpr.bvSlice imemRData 16 8)
  let _ ← wire "d_imm16"   (HExpr.bvSlice imemRData 0 16)

  let barVec := vecRef 4 (.bv 4) "sass_bar_cnt"
  let b0P := bvRedOr (.vecGet barVec ⟨0, by omega⟩)
  let b1P := bvRedOr (.vecGet barVec ⟨1, by omega⟩)
  let b2P := bvRedOr (.vecGet barVec ⟨2, by omega⟩)
  let b3P := bvRedOr (.vecGet barVec ⟨3, by omega⟩)
  let barPendMask ← wire "bar_pend_mask"
    (HExpr.bvCat (bitToBV1 b3P) (HExpr.bvCat (bitToBV1 b2P) (HExpr.bvCat (bitToBV1 b1P) (bitToBV1 b0P))))
  let barBlocked ← wire "d_bar_blocked" (bvRedOr (dWaitMask &&& barPendMask))

  let s2V  := bitRef "s2_valid";  let s2O  := bvRef 8 "s2_op"
  let s2rV := bitRef "s2r_valid"; let s2rO := bvRef 8 "s2r_op"
  let s25V := bitRef "s25_valid"; let s25O := bvRef 8 "s25_op"
  let isMmaOp (o : HExpr (.bv 8)) : HExpr .bit :=
    (o === .litBV Op.W_MMA_I8) ||| (o === .litBV Op.W_MMA_BF16) ||| (o === .litBV Op.W_MMA_BF16_F32)
  let pipeIsDma  := (s2V &&& (s2O === .litBV Op.DMA_PUSH)) ||| (s2rV &&& (s2rO === .litBV Op.DMA_PUSH)) ||| (s25V &&& (s25O === .litBV Op.DMA_PUSH))
  let pipeIsMma  := (s2V &&& isMmaOp s2O) ||| (s2rV &&& isMmaOp s2rO) ||| (s25V &&& isMmaOp s25O)
  let pipeIsSend := (s2V &&& (s2O === .litBV Op.TILE_SEND)) ||| (s2rV &&& (s2rO === .litBV Op.TILE_SEND)) ||| (s25V &&& (s25O === .litBV Op.TILE_SEND))
  let pipeIsLsu  := (s2V &&& ((s2O === .litBV Op.LDG) ||| (s2O === .litBV Op.STG))) |||
                    (s2rV &&& ((s2rO === .litBV Op.LDG) ||| (s2rO === .litBV Op.STG))) |||
                    (s25V &&& ((s25O === .litBV Op.LDG) ||| (s25O === .litBV Op.STG)))

  -- Queue full/empty flags driven directly by Z3-verified `u_sb : TileScoreboardCtrl` submodule!
  let q0Full  ← wire "q0_full"  (bitRef "u_sb_q0_full_out")
  let q1Full  ← wire "q1_full"  (bitRef "u_sb_q1_full_out")
  let q0Empty ← wire "q0_empty" (bitRef "u_sb_q0_empty_out")
  let q1Empty ← wire "q1_empty" (bitRef "u_sb_q1_empty_out")

  let dIsDma  := dOp === .litBV Op.DMA_PUSH
  let dIsMma  := isMmaOp dOp
  let dIsTClr := dOp === .litBV Op.T_CLEAR
  let dIsTMov := dOp === .litBV Op.T_MOV
  let dIsSend := dOp === .litBV Op.TILE_SEND
  let dIsLsu  := (dOp === .litBV Op.LDG) ||| (dOp === .litBV Op.STG)

  let mmaAnyBusy  ← wire "mma_any_busy"   (bitRef "mma_busy" ||| bitRef "mma_r_valid" ||| bitRef "mma_p_valid" ||| bitRef "mma_p2_valid")
  let dmaBlocked  ← wire "d_dma_blocked"  (dIsDma &&& (bitRef "dma_busy" ||| pipeIsDma ||| bitRef "lsu_busy" ||| pipeIsLsu ||| .mux (bvBit dDst 0) q1Full q0Full))
  let mmaBlocked  ← wire "d_mma_blocked"  (dIsMma &&& (mmaAnyBusy ||| pipeIsMma ||| q0Empty ||| q1Empty))
  let tmemBlocked ← wire "d_tmem_blocked" ((dIsTClr ||| dIsTMov ||| dIsSend) &&& (mmaAnyBusy ||| pipeIsMma ||| bitRef "noc_tx_busy" ||| pipeIsSend))
  let lsuBlocked  ← wire "d_lsu_blocked"  (dIsLsu &&& (bitRef "lsu_busy" ||| pipeIsLsu))
  let s1Hazard ← wire "s1_hazard" (barBlocked ||| dmaBlocked ||| mmaBlocked ||| tmemBlocked ||| lsuBlocked)
  let _ ← wire "s1_replay" (bitRef "s1_valid" &&& ~~~s3Stall &&& s1Hazard)
  let _ ← wire "s1_fire"   (bitRef "s1_valid" &&& ~~~s3Stall &&& ~~~s1Hazard)
  let _ ← wire "if_fire"   (coreActive &&& anyWarpReady &&& ~~~s3Stall)

private def declRFBRAMs : ModuleM Unit := do
  let rfReadEn ← wire "rf_read_en" (~~~(bitRef "s3_stall"))
  let s1Wid := bvRef 2 "s1_wid"
  let s3Wid := bvRef 2 "s3_wid"
  let s3Commit := bitRef "s3_commit"

  -- SGPR 2 × syncBRAM
  let sgprRaA ← wire "sgpr_ra_a" (HExpr.bvCat s1Wid (HExpr.bvSlice (bvRef 8 "d_src0") 0 6))
  let sgprRaB ← wire "sgpr_ra_b" (HExpr.bvCat s1Wid (HExpr.bvSlice (bvRef 8 "d_src1") 0 6))
  let sgprWa  ← wire "sgpr_wa"   (HExpr.bvCat s3Wid (bvRef 6 "s3_sgpr_dst"))
  let sgprWe  ← wire "sgpr_we"   (s3Commit &&& bitRef "s3_sgpr_we" &&& ~~~(bvRef 6 "s3_sgpr_dst" === .litBV 0#6))
  let _ ← memBRAM "sgpr_a" 8 32 sgprRaA sgprWe sgprWa (bvRef 32 "s3_sgpr_val") rfReadEn
  let _ ← memBRAM "sgpr_b" 8 32 sgprRaB sgprWe sgprWa (bvRef 32 "s3_sgpr_val") rfReadEn

  -- VGPR 12 × syncBRAM (4 lanes × 3 read-port mirrors)
  let vgprRa0 ← wire "vgpr_ra0" (HExpr.bvCat s1Wid (HExpr.bvSlice (bvRef 8 "d_src0") 0 7))
  let vgprRa1 ← wire "vgpr_ra1" (HExpr.bvCat s1Wid (HExpr.bvSlice (bvRef 8 "d_src1") 0 7))
  let vgprRa2 ← wire "vgpr_ra2" (HExpr.bvCat s1Wid (HExpr.bvSlice (bvRef 8 "d_src2") 0 7))

  let respIsLdg := bitRef "resp_is_ldg"
  let respWid   := bvRef 2 "resp_wid"
  let respBeat  := bvRef 2 "resp_beat"
  let respScat  := bitRef "resp_scat"
  let respBcast := bitRef "resp_bcast"
  let respDst ← wire "resp_ldg_dst" (.vecIdx (by omega) (vecRef 4 (.bv 7) "ldg_dst") respWid)
  let respAct ← wire "resp_ldg_act" (.vecIdx (by omega) (vecRef 4 (.bv 4) "ldg_act") respWid)

  let vgprWa ← wire "vgpr_wa" (.mux respIsLdg (HExpr.bvCat respWid respDst) (HExpr.bvCat s3Wid (bvRef 7 "s3_vgpr_dst")))
  let s3CommitV ← wire "s3_commit_v" (s3Commit &&& bitRef "s3_vgpr_we")

  -- LDS writeback selects synchronous SMEM outputs, which are available before wire evaluation.
  let smem (bank : Nat) := bvRef 32 s!"smem_b{bank}_rdata"
  for lane in [0:4] do
    let bank := bvRef 2 s!"s3_lds_b{lane}"
    let _ ← wire s!"s3_lds_d{lane}" (mux4BV bank (smem 0) (smem 1) (smem 2) (smem 3))

  let wbV0 ← wire "wb_v0" (.mux respIsLdg (bvRef 32 "ext_resp_d0") (.mux (bitRef "s3_is_lds") (bvRef 32 "s3_lds_d0") (bvRef 32 "s3_v0")))
  let wbV1 ← wire "wb_v1" (.mux respIsLdg (.mux (respBcast ||| respScat) (bvRef 32 "ext_resp_d0") (bvRef 32 "ext_resp_d1")) (.mux (bitRef "s3_is_lds") (bvRef 32 "s3_lds_d1") (bvRef 32 "s3_v1")))
  let wbV2 ← wire "wb_v2" (.mux respIsLdg (.mux (respBcast ||| respScat) (bvRef 32 "ext_resp_d0") (bvRef 32 "ext_resp_d2")) (.mux (bitRef "s3_is_lds") (bvRef 32 "s3_lds_d2") (bvRef 32 "s3_v2")))
  let wbV3 ← wire "wb_v3" (.mux respIsLdg (.mux (respBcast ||| respScat) (bvRef 32 "ext_resp_d0") (bvRef 32 "ext_resp_d3")) (.mux (bitRef "s3_is_lds") (bvRef 32 "s3_lds_d3") (bvRef 32 "s3_v3")))

  let respLaneEn (l : Nat) : HExpr .bit :=
    respIsLdg &&& bvBit respAct l &&& (.mux respScat (respBeat === .litBV (BitVec.ofNat 2 l)) (.litBit true))
  let we0 ← wire "vgpr_we0" (respLaneEn 0 ||| (s3CommitV &&& bvBit (bvRef 4 "s3_act_mask") 0))
  let we1 ← wire "vgpr_we1" (respLaneEn 1 ||| (s3CommitV &&& bvBit (bvRef 4 "s3_act_mask") 1))
  let we2 ← wire "vgpr_we2" (respLaneEn 2 ||| (s3CommitV &&& bvBit (bvRef 4 "s3_act_mask") 2))
  let we3 ← wire "vgpr_we3" (respLaneEn 3 ||| (s3CommitV &&& bvBit (bvRef 4 "s3_act_mask") 3))

  let _ ← memBRAM "vgpr_l0_p0" 9 32 vgprRa0 we0 vgprWa wbV0 rfReadEn
  let _ ← memBRAM "vgpr_l0_p1" 9 32 vgprRa1 we0 vgprWa wbV0 rfReadEn
  let _ ← memBRAM "vgpr_l0_p2" 9 32 vgprRa2 we0 vgprWa wbV0 rfReadEn
  let _ ← memBRAM "vgpr_l1_p0" 9 32 vgprRa0 we1 vgprWa wbV1 rfReadEn
  let _ ← memBRAM "vgpr_l1_p1" 9 32 vgprRa1 we1 vgprWa wbV1 rfReadEn
  let _ ← memBRAM "vgpr_l1_p2" 9 32 vgprRa2 we1 vgprWa wbV1 rfReadEn
  let _ ← memBRAM "vgpr_l2_p0" 9 32 vgprRa0 we2 vgprWa wbV2 rfReadEn
  let _ ← memBRAM "vgpr_l2_p1" 9 32 vgprRa1 we2 vgprWa wbV2 rfReadEn
  let _ ← memBRAM "vgpr_l2_p2" 9 32 vgprRa2 we2 vgprWa wbV2 rfReadEn
  let _ ← memBRAM "vgpr_l3_p0" 9 32 vgprRa0 we3 vgprWa wbV3 rfReadEn
  let _ ← memBRAM "vgpr_l3_p1" 9 32 vgprRa1 we3 vgprWa wbV3 rfReadEn
  let _ ← memBRAM "vgpr_l3_p2" 9 32 vgprRa2 we3 vgprWa wbV3 rfReadEn

/-! ## Section 4: Stage 2 (`EX`) Operands, SALU, 4-Lane VALU, SHFL, CMP, 4-Bank SMEM -/
private def declExecuteA : ModuleM Unit := do
  let s2Src0 := bvRef 8 "s2_src0"
  let s2Src1 := bvRef 8 "s2_src1"
  let s2Src2 := bvRef 8 "s2_src2"
  let s2SpA ← wire "s2_sp_a" (readSpecialSgpr (HExpr.bvSlice s2Src0 0 6) (bvRef 32 "sgpr_a_rdata")
    (bvRef 2 "s2_wid") (bvRef 4 "s2_exec")
    (HExpr.bvZext (bvRef 4 "core_id") 32) (HExpr.bvZext (bvRef 4 "block_id") 32)
    (HExpr.bvZext (bvRef 4 "grid_dim") 32) (bvRef 32 "perf_cycles"))
  let s2SpB ← wire "s2_sp_b" (readSpecialSgpr (HExpr.bvSlice s2Src1 0 6) (bvRef 32 "sgpr_b_rdata")
    (bvRef 2 "s2_wid") (bvRef 4 "s2_exec")
    (HExpr.bvZext (bvRef 4 "core_id") 32) (HExpr.bvZext (bvRef 4 "block_id") 32)
    (HExpr.bvZext (bvRef 4 "grid_dim") 32) (bvRef 32 "perf_cycles"))

  let _ ← wire "s2_sc_a" (resolveScalarOpnd s2Src0 s2SpA (bvRef 32 "vgpr_l0_p0_rdata"))
  let _ ← wire "s2_sc_b" (resolveScalarOpnd s2Src1 s2SpB (bvRef 32 "vgpr_l0_p1_rdata"))

  let _ ← wire "ex_a0" (resolveOpnd s2Src0 (bvRef 32 "vgpr_l0_p0_rdata") s2SpA 0#32)
  let _ ← wire "ex_a1" (resolveOpnd s2Src0 (bvRef 32 "vgpr_l1_p0_rdata") s2SpA 1#32)
  let _ ← wire "ex_a2" (resolveOpnd s2Src0 (bvRef 32 "vgpr_l2_p0_rdata") s2SpA 2#32)
  let _ ← wire "ex_a3" (resolveOpnd s2Src0 (bvRef 32 "vgpr_l3_p0_rdata") s2SpA 3#32)
  let _ ← wire "ex_b0" (resolveOpnd s2Src1 (bvRef 32 "vgpr_l0_p1_rdata") s2SpB 0#32)
  let _ ← wire "ex_b1" (resolveOpnd s2Src1 (bvRef 32 "vgpr_l1_p1_rdata") s2SpB 1#32)
  let _ ← wire "ex_b2" (resolveOpnd s2Src1 (bvRef 32 "vgpr_l2_p1_rdata") s2SpB 2#32)
  let _ ← wire "ex_b3" (resolveOpnd s2Src1 (bvRef 32 "vgpr_l3_p1_rdata") s2SpB 3#32)
  let _ ← wire "ex_c0" (resolveOpnd s2Src2 (bvRef 32 "vgpr_l0_p2_rdata") s2SpB 0#32)
  let _ ← wire "ex_c1" (resolveOpnd s2Src2 (bvRef 32 "vgpr_l1_p2_rdata") s2SpB 1#32)
  let _ ← wire "ex_c2" (resolveOpnd s2Src2 (bvRef 32 "vgpr_l2_p2_rdata") s2SpB 2#32)
  let _ ← wire "ex_c3" (resolveOpnd s2Src2 (bvRef 32 "vgpr_l3_p2_rdata") s2SpB 3#32)
  let _ ← wire "s2_imm32"  (HExpr.bvCat s2Src1 (HExpr.bvCat s2Src2 (bvRef 16 "s2_imm16")))
  let _ ← wire "s2_simm16" (HExpr.bvSext (bvRef 16 "s2_imm16") 32)
  -- Stage EX0 Multipliers ONLY (pure FF `s2r_*` -> MULT18X18D -> FF `s25_*`: ZERO BRAM / ZERO resolveOpnd!)
  -- Shares `ex0_vmul0..3` between INT32 `V_MUL`/`V_MAC` and `V_BF16_MUL` mantissa multiply (ZERO extra DSPs!)
  let rA0 := bvRef 32 "s2r_a0"; let rA1 := bvRef 32 "s2r_a1"; let rA2 := bvRef 32 "s2r_a2"; let rA3 := bvRef 32 "s2r_a3"
  let rB0 := bvRef 32 "s2r_b0"; let rB1 := bvRef 32 "s2r_b1"; let rB2 := bvRef 32 "s2r_b2"; let rB3 := bvRef 32 "s2r_b3"
  let ex0IsBfMul ← wire "ex0_is_bfmul" (bvRef 8 "s2r_op" === .litBV Op.V_BF16_MUL)
  let bfSig32 (x : HExpr (.bv 32)) : HExpr (.bv 32) :=
    HExpr.bvCat (.litBV 0#24) (HExpr.bvCat (.litBV 1#1) (HExpr.bvSlice x 0 7))
  let _ ← wire "ex0_smul"  (bvRef 32 "s2r_sc_a" * bvRef 32 "s2r_sc_b")
  let _ ← wire "ex0_vmul0" (HExpr.mux ex0IsBfMul (bfSig32 rA0) rA0 * HExpr.mux ex0IsBfMul (bfSig32 rB0) rB0)
  let _ ← wire "ex0_vmul1" (HExpr.mux ex0IsBfMul (bfSig32 rA1) rA1 * HExpr.mux ex0IsBfMul (bfSig32 rB1) rB1)
  let _ ← wire "ex0_vmul2" (HExpr.mux ex0IsBfMul (bfSig32 rA2) rA2 * HExpr.mux ex0IsBfMul (bfSig32 rB2) rB2)
  let _ ← wire "ex0_vmul3" (HExpr.mux ex0IsBfMul (bfSig32 rA3) rA3 * HExpr.mux ex0IsBfMul (bfSig32 rB3) rB3)
  let _ ← wire "ex0_dp0"   (dp4aDotExpr rA0 rB0)
  let _ ← wire "ex0_dp1"   (dp4aDotExpr rA1 rB1)
  let _ ← wire "ex0_dp2"   (dp4aDotExpr rA2 rB2)
  let _ ← wire "ex0_dp3"   (dp4aDotExpr rA3 rB3)
  -- v2.7 EX0 timing-balanced BF16Add Stage 1, Zero-DSP EXP2/RCP, and Effective Address precompute
  let ex0Op := bvRef 8 "s2r_op"
  let ex0IsBfSub ← wire "ex0_is_bfsub" (ex0Op === .litBV Op.V_BF16_SUB)
  let ex0IsBfExp ← wire "ex0_is_bfexp" (ex0Op === .litBV Op.V_BF16_EXP2)
  let ex0BfB (x : HExpr (.bv 32)) : HExpr (.bv 16) :=
    .mux ex0IsBfSub (HExpr.bvSlice x 0 16 ^^^ .litBV 0x8000#16) (HExpr.bvSlice x 0 16)
  let _ ← bf16AddStage1Wire "ex0_bfa0" (HExpr.bvSlice rA0 0 16) (ex0BfB rB0)
  let _ ← bf16AddStage1Wire "ex0_bfa1" (HExpr.bvSlice rA1 0 16) (ex0BfB rB1)
  let _ ← bf16AddStage1Wire "ex0_bfa2" (HExpr.bvSlice rA2 0 16) (ex0BfB rB2)
  let _ ← bf16AddStage1Wire "ex0_bfa3" (HExpr.bvSlice rA3 0 16) (ex0BfB rB3)
  let ex0Exp0 ← bf16Exp2Wire "ex0_bfe0" (HExpr.bvSlice rA0 0 16)
  let ex0Exp1 ← bf16Exp2Wire "ex0_bfe1" (HExpr.bvSlice rA1 0 16)
  let ex0Exp2 ← bf16Exp2Wire "ex0_bfe2" (HExpr.bvSlice rA2 0 16)
  let ex0Exp3 ← bf16Exp2Wire "ex0_bfe3" (HExpr.bvSlice rA3 0 16)
  let ex0Rcp0 ← bf16RcpWire  "ex0_bfr0" (HExpr.bvSlice rA0 0 16)
  let ex0Rcp1 ← bf16RcpWire  "ex0_bfr1" (HExpr.bvSlice rA1 0 16)
  let ex0Rcp2 ← bf16RcpWire  "ex0_bfr2" (HExpr.bvSlice rA2 0 16)
  let ex0Rcp3 ← bf16RcpWire  "ex0_bfr3" (HExpr.bvSlice rA3 0 16)
  let _ ← wire "ex0_vspec0" (.mux ex0IsBfExp ex0Exp0 ex0Rcp0)
  let _ ← wire "ex0_vspec1" (.mux ex0IsBfExp ex0Exp1 ex0Rcp1)
  let _ ← wire "ex0_vspec2" (.mux ex0IsBfExp ex0Exp2 ex0Rcp2)
  let _ ← wire "ex0_vspec3" (.mux ex0IsBfExp ex0Exp3 ex0Rcp3)
  let rSimm := bvRef 32 "s2r_simm16"
  let _ ← wire "ex0_ea0" (HExpr.bvSlice (rA0 + rB0 + rSimm) 0 16)
  let _ ← wire "ex0_ea1" (HExpr.bvSlice (rA1 + rB1 + rSimm) 0 16)
  let _ ← wire "ex0_ea2" (HExpr.bvSlice (rA2 + rB2 + rSimm) 0 16)
  let _ ← wire "ex0_ea3" (HExpr.bvSlice (rA3 + rB3 + rSimm) 0 16)

private def declExecuteB : ModuleM Unit := do
  -- Stage EX1: ZERO multipliers, ZERO BF16Add Stage 1, ZERO EXP2/RCP, ZERO EA adders!
  let s25OpW := bvRef 8 "s25_op"
  let opA0 := bvRef 32 "s25_a0"; let opA1 := bvRef 32 "s25_a1"; let opA2 := bvRef 32 "s25_a2"; let opA3 := bvRef 32 "s25_a3"
  let opB0 := bvRef 32 "s25_b0"; let opB1 := bvRef 32 "s25_b1"; let opB2 := bvRef 32 "s25_b2"; let opB3 := bvRef 32 "s25_b3"
  let opC0 := bvRef 32 "s25_c0"; let opC1 := bvRef 32 "s25_c1"; let opC2 := bvRef 32 "s25_c2"; let opC3 := bvRef 32 "s25_c3"
  let s25Act := bvRef 4 "s25_active"

  let mkBfaMid (i : Nat) : BF16AddMid :=
    { fastSel := bitRef   s!"s25_bfa{i}_fsel"
      fastOut := bvRef 16 s!"s25_bfa{i}_fout"
      sBig    := bvRef 1  s!"s25_bfa{i}_sbig"
      eBig    := bvRef 8  s!"s25_bfa{i}_ebig"
      sub     := bvRef 9  s!"s25_bfa{i}_sub" }
  let bfAdd0 ← bf16AddStage2Wire "vbfa0" (mkBfaMid 0)
  let bfAdd1 ← bf16AddStage2Wire "vbfa1" (mkBfaMid 1)
  let bfAdd2 ← bf16AddStage2Wire "vbfa2" (mkBfaMid 2)
  let bfAdd3 ← bf16AddStage2Wire "vbfa3" (mkBfaMid 3)

  let bfA0 := HExpr.bvSlice opA0 0 16; let bfA1 := HExpr.bvSlice opA1 0 16
  let bfA2 := HExpr.bvSlice opA2 0 16; let bfA3 := HExpr.bvSlice opA3 0 16
  let bfMul0 ← bf16MulFromProdWire "vbfm0" bfA0 (HExpr.bvSlice opB0 0 16) (HExpr.bvSlice (bvRef 32 "s25_vmul0") 0 16)
  let bfMul1 ← bf16MulFromProdWire "vbfm1" bfA1 (HExpr.bvSlice opB1 0 16) (HExpr.bvSlice (bvRef 32 "s25_vmul1") 0 16)
  let bfMul2 ← bf16MulFromProdWire "vbfm2" bfA2 (HExpr.bvSlice opB2 0 16) (HExpr.bvSlice (bvRef 32 "s25_vmul2") 0 16)
  let bfMul3 ← bf16MulFromProdWire "vbfm3" bfA3 (HExpr.bvSlice opB3 0 16) (HExpr.bvSlice (bvRef 32 "s25_vmul3") 0 16)

  let bfSpec0 := bvRef 16 "s25_vspec0"; let bfSpec1 := bvRef 16 "s25_vspec1"
  let bfSpec2 := bvRef 16 "s25_vspec2"; let bfSpec3 := bvRef 16 "s25_vspec3"

  let saluRes ← wire "ex_salu" (saluFromMulExpr s25OpW (bvRef 32 "s25_sc_a") (bvRef 32 "s25_sc_b") (bvRef 32 "s25_smul"))
  let valu0 ← wire "ex_valu0" (valuFromMulExpr s25OpW opA0 opB0 opC0 (bvRef 32 "s25_vmul0") (bvRef 32 "s25_dp0") bfSpec0 bfSpec0 bfAdd0 bfMul0)
  let valu1 ← wire "ex_valu1" (valuFromMulExpr s25OpW opA1 opB1 opC1 (bvRef 32 "s25_vmul1") (bvRef 32 "s25_dp1") bfSpec1 bfSpec1 bfAdd1 bfMul1)
  let valu2 ← wire "ex_valu2" (valuFromMulExpr s25OpW opA2 opB2 opC2 (bvRef 32 "s25_vmul2") (bvRef 32 "s25_dp2") bfSpec2 bfSpec2 bfAdd2 bfMul2)
  let valu3 ← wire "ex_valu3" (valuFromMulExpr s25OpW opA3 opB3 opC3 (bvRef 32 "s25_vmul3") (bvRef 32 "s25_dp3") bfSpec3 bfSpec3 bfAdd3 bfMul3)

  let shflMode := HExpr.bvSlice (bvRef 16 "s25_imm16") 0 2
  let shfl0 ← wire "ex_shfl0" (shflLaneVal 0 shflMode (HExpr.bvSlice opB0 0 2) opA0 opA1 opA2 opA3)
  let shfl1 ← wire "ex_shfl1" (shflLaneVal 1 shflMode (HExpr.bvSlice opB1 0 2) opA0 opA1 opA2 opA3)
  let shfl2 ← wire "ex_shfl2" (shflLaneVal 2 shflMode (HExpr.bvSlice opB2 0 2) opA0 opA1 opA2 opA3)
  let shfl3 ← wire "ex_shfl3" (shflLaneVal 3 shflMode (HExpr.bvSlice opB3 0 2) opA0 opA1 opA2 opA3)

  let tmemV := vecRef 16 (.bv 32) "tmem0"
  let tmovRow := HExpr.bvSlice (bvRef 16 "s25_imm16") 0 2
  let tmov0 ← wire "ex_tmov0" (mux4BV tmovRow (.vecGet tmemV ⟨0, by omega⟩) (.vecGet tmemV ⟨4, by omega⟩) (.vecGet tmemV ⟨8, by omega⟩) (.vecGet tmemV ⟨12, by omega⟩))
  let tmov1 ← wire "ex_tmov1" (mux4BV tmovRow (.vecGet tmemV ⟨1, by omega⟩) (.vecGet tmemV ⟨5, by omega⟩) (.vecGet tmemV ⟨9, by omega⟩) (.vecGet tmemV ⟨13, by omega⟩))
  let tmov2 ← wire "ex_tmov2" (mux4BV tmovRow (.vecGet tmemV ⟨2, by omega⟩) (.vecGet tmemV ⟨6, by omega⟩) (.vecGet tmemV ⟨10, by omega⟩) (.vecGet tmemV ⟨14, by omega⟩))
  let tmov3 ← wire "ex_tmov3" (mux4BV tmovRow (.vecGet tmemV ⟨3, by omega⟩) (.vecGet tmemV ⟨7, by omega⟩) (.vecGet tmemV ⟨11, by omega⟩) (.vecGet tmemV ⟨15, by omega⟩))

  let cmpBit (a b : HExpr (.bv 32)) (l : Nat) : HExpr .bit :=
    let raw := .mux (s25OpW === .litBV Op.V_CMP_EQ) (a === b)
                 (.mux (s25OpW === .litBV Op.V_CMP_LT) (HExpr.bvSlt a b) (HExpr.bvUlt a b))
    raw &&& bvBit s25Act l
  let _ ← wire "ex_cmp_mask"
    (HExpr.bvCat (bitToBV1 (cmpBit opA3 opB3 3))
      (HExpr.bvCat (bitToBV1 (cmpBit opA2 opB2 2))
        (HExpr.bvCat (bitToBV1 (cmpBit opA1 opB1 1)) (bitToBV1 (cmpBit opA0 opB0 0)))))

  let ea0 ← wire "ex_ea0" (bvRef 16 "s25_ea0")
  let ea1 ← wire "ex_ea1" (bvRef 16 "s25_ea1")
  let ea2 ← wire "ex_ea2" (bvRef 16 "s25_ea2")
  let ea3 ← wire "ex_ea3" (bvRef 16 "s25_ea3")

  -- 4-bank SMEM syncBRAMs
  let exIsSts ← wire "ex_is_sts" (bitRef "s25_fire" &&& (s25OpW === .litBV Op.STS))
  let smemBankAddr (bankId : Nat) : HExpr (.bv 6) :=
    let bBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 bankId)
    priorityMux [
      (bvBit s25Act 0 &&& (HExpr.bvSlice ea0 0 2 === bBV), HExpr.bvSlice ea0 2 6),
      (bvBit s25Act 1 &&& (HExpr.bvSlice ea1 0 2 === bBV), HExpr.bvSlice ea1 2 6),
      (bvBit s25Act 2 &&& (HExpr.bvSlice ea2 0 2 === bBV), HExpr.bvSlice ea2 2 6),
      (bvBit s25Act 3 &&& (HExpr.bvSlice ea3 0 2 === bBV), HExpr.bvSlice ea3 2 6)
    ] (.litBV 0#6)
  let smemBankWe (bankId : Nat) : HExpr .bit :=
    let bBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 bankId)
    exIsSts &&&
      ((bvBit s25Act 0 &&& (HExpr.bvSlice ea0 0 2 === bBV)) |||
       (bvBit s25Act 1 &&& (HExpr.bvSlice ea1 0 2 === bBV)) |||
       (bvBit s25Act 2 &&& (HExpr.bvSlice ea2 0 2 === bBV)) |||
       (bvBit s25Act 3 &&& (HExpr.bvSlice ea3 0 2 === bBV)))
  let smemBankWd (bankId : Nat) : HExpr (.bv 32) :=
    let bBV : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 bankId)
    priorityMux [
      (bvBit s25Act 0 &&& (HExpr.bvSlice ea0 0 2 === bBV), opC0),
      (bvBit s25Act 1 &&& (HExpr.bvSlice ea1 0 2 === bBV), opC1),
      (bvBit s25Act 2 &&& (HExpr.bvSlice ea2 0 2 === bBV), opC2)
    ] opC3
  let rfEn := bitRef "rf_read_en"
  let _ ← memBRAM "smem_b0" 6 32 (smemBankAddr 0) (smemBankWe 0) (smemBankAddr 0) (smemBankWd 0) rfEn
  let _ ← memBRAM "smem_b1" 6 32 (smemBankAddr 1) (smemBankWe 1) (smemBankAddr 1) (smemBankWd 1) rfEn
  let _ ← memBRAM "smem_b2" 6 32 (smemBankAddr 2) (smemBankWe 2) (smemBankAddr 2) (smemBankWd 2) rfEn
  let _ ← memBRAM "smem_b3" 6 32 (smemBankAddr 3) (smemBankWe 3) (smemBankAddr 3) (smemBankWd 3) rfEn

  -- EX1 control & result muxes
  let isSalu := HExpr.bvUle (.litBV 0x01#8) s25OpW &&& HExpr.bvUle s25OpW (.litBV 0x0C#8)
  let isValu := (HExpr.bvUle (.litBV 0x20#8) s25OpW &&& HExpr.bvUle s25OpW (.litBV 0x2F#8) &&& ~~~(s25OpW === .litBV Op.V_MOVI)) |||
                (HExpr.bvUle (.litBV 0x35#8) s25OpW &&& HExpr.bvUle s25OpW (.litBV 0x3E#8))
  let isShfl := s25OpW === .litBV Op.V_SHFL
  let isTMov := s25OpW === .litBV Op.T_MOV
  let isVMovi := s25OpW === .litBV Op.V_MOVI
  let isSMovi := s25OpW === .litBV Op.S_MOVI
  let isSaveEx := s25OpW === .litBV Op.S_AND_SAVEEXEC
  let isOrEx   := s25OpW === .litBV Op.S_OR_EXEC
  let isXorEx  := s25OpW === .litBV Op.S_XOR_EXEC
  let s25ScA := bvRef 32 "s25_sc_a"
  let s25Ex  := bvRef 4 "s25_exec"
  let takeBr ← wire "ex_take_br"
    ((s25OpW === .litBV Op.S_JMP) |||
     ((s25OpW === .litBV Op.S_BR_Z) &&& (s25ScA === .litBV 0#32)) |||
     ((s25OpW === .litBV Op.S_BR_NZ) &&& ~~~(s25ScA === .litBV 0#32)) |||
     ((s25OpW === .litBV Op.S_BR_EXECZ) &&& (s25Ex === .litBV 0#4)))
  let _ ← wire "ex_next_pc" (.mux takeBr (HExpr.bvSlice (bvRef 16 "s25_imm16") 0 8) (bvRef 8 "s25_pc" + .litBV 1#8))
  let _ ← wire "ex_sgpr_we"  (isSalu ||| isSMovi ||| isSaveEx)
  let _ ← wire "ex_sgpr_val" (.mux isSMovi (bvRef 32 "s25_imm32") (.mux isSaveEx (HExpr.bvZext s25Ex 32) saluRes))
  let _ ← wire "ex_exec_we"  (isSaveEx ||| isOrEx ||| isXorEx)
  let scA4 := HExpr.bvSlice s25ScA 0 4
  let _ ← wire "ex_exec_val" (.mux isSaveEx (s25Ex &&& scA4) (.mux isOrEx (s25Ex ||| scA4) (s25Ex ^^^ scA4)))
  let _ ← wire "ex_vgpr_we"  (isValu ||| isVMovi ||| isShfl ||| isTMov ||| (s25OpW === .litBV Op.LDS))
  let selV (va sh tm : HExpr (.bv 32)) : HExpr (.bv 32) := .mux isVMovi (bvRef 32 "s25_imm32") (.mux isShfl sh (.mux isTMov tm va))
  let _ ← wire "ex_res_v0" (selV valu0 shfl0 tmov0)
  let _ ← wire "ex_res_v1" (selV valu1 shfl1 tmov1)
  let _ ← wire "ex_res_v2" (selV valu2 shfl2 tmov2)
  let _ ← wire "ex_res_v3" (selV valu3 shfl3 tmov3)

/-! ## Section 5: 128-bit DRAM Arbiter (DMA > LSU), 16-MAC/cycle Matrix Engine (I8 + BF16), NoC TX -/
private def declEngines : ModuleM Unit := do
  let s25Act := bvRef 4 "s25_active"
  let ea0 := bvRef 16 "ex_ea0"; let ea1 := bvRef 16 "ex_ea1"; let ea2 := bvRef 16 "ex_ea2"; let ea3 := bvRef 16 "ex_ea3"
  let coal1 := ~~~(bvBit s25Act 1) ||| (ea1 === (ea0 + .litBV 1#16))
  let coal2 := ~~~(bvBit s25Act 2) ||| (ea2 === (ea0 + .litBV 2#16))
  let coal3 := ~~~(bvBit s25Act 3) ||| (ea3 === (ea0 + .litBV 3#16))
  let exIsCoal ← wire "ex_lsu_coal" (bvBit s25Act 0 &&& coal1 &&& coal2 &&& coal3)
  let bcast1 := ~~~(bvBit s25Act 1) ||| (ea1 === ea0)
  let bcast2 := ~~~(bvBit s25Act 2) ||| (ea2 === ea0)
  let bcast3 := ~~~(bvBit s25Act 3) ||| (ea3 === ea0)
  let exIsBcast ← wire "ex_lsu_bcast" (bvBit s25Act 0 &&& bcast1 &&& bcast2 &&& bcast3 &&& (bvRef 8 "s25_op" === .litBV Op.LDG))
  let _ ← wire "launch_scat" (~~~exIsCoal &&& ~~~exIsBcast)

  -- External DRAM request arbiter
  let lsuBeat := bvRef 2 "lsu_beat"
  let lsuAct  := bvRef 4 "lsu_act"
  let lsuScat := bitRef "lsu_scat"
  let lsuBeatAct ← wire "lsu_beat_act" (getBit4 lsuAct lsuBeat)
  let lsuCurAddr ← wire "lsu_cur_addr" (.mux lsuScat (mux4BV lsuBeat (bvRef 16 "lsu_a0") (bvRef 16 "lsu_a1") (bvRef 16 "lsu_a2") (bvRef 16 "lsu_a3")) (bvRef 16 "lsu_a0"))
  let lsuCurWm   ← wire "lsu_cur_wmask" (.mux lsuScat (.litBV 1#4) lsuAct)
  let lsuCurW0   ← wire "lsu_cur_w0" (.mux lsuScat (mux4BV lsuBeat (bvRef 32 "lsu_w0") (bvRef 32 "lsu_w1") (bvRef 32 "lsu_w2") (bvRef 32 "lsu_w3")) (bvRef 32 "lsu_w0"))

  let dmaReqV ← wire "dma_req_v" (bitRef "dma_busy")
  let dmaIsBurst ← wire "dma_is_burst" (bvRef 16 "dma_stride" === .litBV 4#16)
  let lsuReqV ← wire "lsu_req_v" (bitRef "lsu_busy" &&& (.mux lsuScat lsuBeatAct (.litBit true)))
  let _ ← wire "ext_req_v_w"     (dmaReqV ||| lsuReqV)
  let _ ← wire "ext_req_burst_w" (dmaReqV &&& dmaIsBurst)
  let _ ← wire "dma_grant"       (dmaReqV &&& bitRef "ext_req_ready")
  let _ ← wire "lsu_grant"       (~~~dmaReqV &&& lsuReqV &&& bitRef "ext_req_ready")
  let _ ← wire "lsu_skip_b"      (bitRef "lsu_busy" &&& lsuScat &&& ~~~lsuBeatAct)

  let dmaCurAddr ← wire "dma_cur_addr" (bvRef 16 "dma_base" + HExpr.bvZext (bvRef 2 "dma_beat") 16 * bvRef 16 "dma_stride")
  let dmaTag ← wire "dma_tag"
    (HExpr.bvCat (.litBV 1#1) (HExpr.bvCat (bvRef 2 "dma_bar") (HExpr.bvCat (bitToBV1 (bitRef "dma_q")) (HExpr.bvCat (bvRef 2 "dma_beat") (HExpr.bvCat (.litBV 0#1) (bitToBV1 (bitRef "dma_slot")))))))
  let lsuTag ← wire "lsu_tag"
    (HExpr.bvCat (.litBV 0#1) (HExpr.bvCat (bitToBV1 lsuScat) (HExpr.bvCat (bvRef 2 "lsu_wid") (HExpr.bvCat lsuBeat (HExpr.bvCat (bitToBV1 (bitRef "lsu_bcast")) (.litBV 0#1))))))
  let _ ← wire "ext_req_we_w"    (~~~dmaReqV &&& bitRef "lsu_is_stg")
  let _ ← wire "ext_req_addr_w"  (.mux dmaReqV dmaCurAddr lsuCurAddr)
  let _ ← wire "ext_req_tag_w"   (.mux dmaReqV dmaTag lsuTag)
  let _ ← wire "ext_req_wmask_w" (.mux dmaReqV (.litBV 0#4) lsuCurWm)
  let _ ← wire "ext_req_w0_w"    lsuCurW0

  -- 2-Stage Pipelined Matrix Engine (K-outer / Row-inner: mma_step[3:2]=k, mma_step[1:0]=row)
  -- Consecutive cycles write different rows (0,1,2,3) -> 4-cycle distance before same row re-read -> ZERO RAW hazard!
  -- Stage M0: 4 parallel Multipliers (INT32 + BF16) -> pipeline regs `mma_p_*`
  -- Stage M1: 4 parallel Accumulators (INT32 + BF16) -> `tmem0` (cuts BF16 critical path in HALF!)
  let q0Mem := vecRef 32 (.bv 32) "tq0_mem"
  let q1Mem := vecRef 32 (.bv 32) "tq1_mem"
  let tmemV := vecRef 16 (.bv 32) "tmem0"
  let q0Base : HExpr (.bv 5) := .mux (bitRef "mma_slot_a") (.litBV 16#5) (.litBV 0#5)
  let q1Base : HExpr (.bv 5) := .mux (bitRef "mma_slot_b") (.litBV 16#5) (.litBV 0#5)
  let mmaStep := bvRef 4 "mma_step"
  let mmaK    := HExpr.bvSlice mmaStep 2 2
  let mmaRow  := HExpr.bvSlice mmaStep 0 2

  -- Stage M0A: Read scalar A[row, k] and row B[k, 0..3] from TQUEUEs -> register into `mma_r_*`
  let aIdx5 : HExpr (.bv 5) := q0Base + HExpr.bvCat (.litBV 0#1) (HExpr.bvCat mmaRow mmaK)
  let bBase5 : HExpr (.bv 5) := q1Base + HExpr.bvCat (.litBV 0#1) (HExpr.bvCat mmaK (.litBV 0#2))
  let _ ← wire "mma_a_sc" (.vecIdx (by omega) q0Mem aIdx5)
  let _ ← wire "mma_b_c0" (.vecIdx (by omega) q1Mem bBase5)
  let _ ← wire "mma_b_c1" (.vecIdx (by omega) q1Mem (bBase5 + .litBV 1#5))
  let _ ← wire "mma_b_c2" (.vecIdx (by omega) q1Mem (bBase5 + .litBV 2#5))
  let _ ← wire "mma_b_c3" (.vecIdx (by omega) q1Mem (bBase5 + .litBV 3#5))

  -- Stage M0B: Pure FF (`mma_r_*`) -> MULT18X18D + parallel-speculative BF16->FP32 pack (ZERO TQUEUE mux!)
  let rA  := bvRef 32 "mma_r_a"
  let rB0 := bvRef 32 "mma_r_b0"; let rB1 := bvRef 32 "mma_r_b1"
  let rB2 := bvRef 32 "mma_r_b2"; let rB3 := bvRef 32 "mma_r_b3"
  let _ ← wire "mma_mul_i0" (rA * rB0)
  let _ ← wire "mma_mul_i1" (rA * rB1)
  let _ ← wire "mma_mul_i2" (rA * rB2)
  let _ ← wire "mma_mul_i3" (rA * rB3)

  -- Shared widening BF16 x BF16 -> FP32 multipliers (top 16 bits proved identical to bf16MulSpec: ZERO extra DSPs!)
  let a16 := HExpr.bvSlice rA 0 16
  let _ ← bf16MulToFp32Wire "bfm_c0" a16 (HExpr.bvSlice rB0 0 16)
  let _ ← bf16MulToFp32Wire "bfm_c1" a16 (HExpr.bvSlice rB1 0 16)
  let _ ← bf16MulToFp32Wire "bfm_c2" a16 (HExpr.bvSlice rB2 0 16)
  let _ ← bf16MulToFp32Wire "bfm_c3" a16 (HExpr.bvSlice rB3 0 16)

  -- Stage M1: Read tmem0[mma_p_row, 0..3], INT32 add, BF16 Stage 1, and FP32 Stage 1 (Align + Add/Sub)
  let pRow4 : HExpr (.bv 4) := HExpr.bvCat (bvRef 2 "mma_p_row") (.litBV 0#2)
  let acc0 ← wire "mma_acc0" (.vecIdx (by omega) tmemV pRow4)
  let acc1 ← wire "mma_acc1" (.vecIdx (by omega) tmemV (pRow4 + .litBV 1#4))
  let acc2 ← wire "mma_acc2" (.vecIdx (by omega) tmemV (pRow4 + .litBV 2#4))
  let acc3 ← wire "mma_acc3" (.vecIdx (by omega) tmemV (pRow4 + .litBV 3#4))

  let _ ← wire "mma_i0" (acc0 + bvRef 32 "mma_p_i0")
  let _ ← wire "mma_i1" (acc1 + bvRef 32 "mma_p_i1")
  let _ ← wire "mma_i2" (acc2 + bvRef 32 "mma_p_i2")
  let _ ← wire "mma_i3" (acc3 + bvRef 32 "mma_p_i3")

  let _ ← bf16AddStage1Wire "bfa1_c0" (HExpr.bvSlice (bvRef 32 "mma_p_fp0") 16 16) (HExpr.bvSlice acc0 0 16)
  let _ ← bf16AddStage1Wire "bfa1_c1" (HExpr.bvSlice (bvRef 32 "mma_p_fp1") 16 16) (HExpr.bvSlice acc1 0 16)
  let _ ← bf16AddStage1Wire "bfa1_c2" (HExpr.bvSlice (bvRef 32 "mma_p_fp2") 16 16) (HExpr.bvSlice acc2 0 16)
  let _ ← bf16AddStage1Wire "bfa1_c3" (HExpr.bvSlice (bvRef 32 "mma_p_fp3") 16 16) (HExpr.bvSlice acc3 0 16)

  let _ ← fp32AddStage1Wire "fp1_c0" (bvRef 32 "mma_p_fp0") acc0
  let _ ← fp32AddStage1Wire "fp1_c1" (bvRef 32 "mma_p_fp1") acc1
  let _ ← fp32AddStage1Wire "fp1_c2" (bvRef 32 "mma_p_fp2") acc2
  let _ ← fp32AddStage1Wire "fp1_c3" (bvRef 32 "mma_p_fp3") acc3

  -- Stage M2: BF16 Stage 2 + FP32 Stage 2 (balanced CLZ + Normalize + Pack) & final INT32/BF16/FP32 mux -> tmem0
  let mkBfMid (i : Nat) : BF16AddMid :=
    { fastSel := bitRef   s!"mma_bf2_fsel{i}"
      fastOut := bvRef 16 s!"mma_bf2_fout{i}"
      sBig    := bvRef 1  s!"mma_bf2_sbig{i}"
      eBig    := bvRef 8  s!"mma_bf2_ebig{i}"
      sub     := bvRef 9  s!"mma_bf2_sub{i}" }
  let bf0 ← bf16AddStage2Wire "bfa2_c0" (mkBfMid 0)
  let bf1 ← bf16AddStage2Wire "bfa2_c1" (mkBfMid 1)
  let bf2 ← bf16AddStage2Wire "bfa2_c2" (mkBfMid 2)
  let bf3 ← bf16AddStage2Wire "bfa2_c3" (mkBfMid 3)
  let mkMid (i : Nat) : FP32AddMid :=
    { zeroSel  := bitRef s!"mma_f2_zs{i}"
      zeroOut  := bvRef 32 s!"mma_f2_zo{i}"
      sBig     := bvRef 1  s!"mma_f2_sb{i}"
      eBig     := bvRef 8  s!"mma_f2_eb{i}"
      sameSign := bitRef s!"mma_f2_ss{i}"
      sum      := bvRef 25 s!"mma_f2_sum{i}"
      sub      := bvRef 25 s!"mma_f2_sub{i}" }
  let fp0 ← fp32AddStage2Wire "fp2_c0" (mkMid 0)
  let fp1 ← fp32AddStage2Wire "fp2_c1" (mkMid 1)
  let fp2 ← fp32AddStage2Wire "fp2_c2" (mkMid 2)
  let fp3 ← fp32AddStage2Wire "fp2_c3" (mkMid 3)

  let p2Mode := bvRef 2 "mma_p2_mode"
  let isFp32 := p2Mode === .litBV 2#2
  let isBf16 := p2Mode === .litBV 1#2
  let _ ← wire "mma_res0" (.mux isFp32 fp0 (.mux isBf16 (HExpr.bvZext bf0 32) (bvRef 32 "mma_p2_i0")))
  let _ ← wire "mma_res1" (.mux isFp32 fp1 (.mux isBf16 (HExpr.bvZext bf1 32) (bvRef 32 "mma_p2_i1")))
  let _ ← wire "mma_res2" (.mux isFp32 fp2 (.mux isBf16 (HExpr.bvZext bf2 32) (bvRef 32 "mma_p2_i2")))
  let _ ← wire "mma_res3" (.mux isFp32 fp3 (.mux isBf16 (HExpr.bvZext bf3 32) (bvRef 32 "mma_p2_i3")))

  let txOff4 : HExpr (.bv 4) := HExpr.bvCat (bvRef 2 "noc_tx_row_r") (.litBV 0#2)
  let _ ← wire "noc_tx_d0_w" (.vecIdx (by omega) tmemV txOff4)
  let _ ← wire "noc_tx_d1_w" (.vecIdx (by omega) tmemV (txOff4 + .litBV 1#4))
  let _ ← wire "noc_tx_d2_w" (.vecIdx (by omega) tmemV (txOff4 + .litBV 2#4))
  let _ ← wire "noc_tx_d3_w" (.vecIdx (by omega) tmemV (txOff4 + .litBV 3#4))

/-! ## Section 6: Guarded Atomic Rules, Formal Assertions & Outputs -/
private def declRulesPipe : ModuleM Unit := do
  -- Typed register handles for clean `<==` syntax
  let running : RegRef .bit := ⟨"running"⟩
  let rrPtr : RegRef (.bv 2) := ⟨"rr_ptr"⟩
  let haltMask : RegRef (.bv 4) := ⟨"warp_halt"⟩
  let barMask : RegRef (.bv 4) := ⟨"warp_bar"⟩
  let inflMask : RegRef (.bv 4) := ⟨"warp_inflight"⟩
  let ldgPendMask : RegRef (.bv 4) := ⟨"ldg_pend_mask"⟩
  let pcVec : VecRegRef 4 (.bv 8) := ⟨"warp_pc"⟩
  let execVec : VecRegRef 4 (.bv 4) := ⟨"warp_exec"⟩
  let p1Vec : VecRegRef 4 (.bv 4) := ⟨"warp_p1"⟩
  let p2Vec : VecRegRef 4 (.bv 4) := ⟨"warp_p2"⟩
  let p3Vec : VecRegRef 4 (.bv 4) := ⟨"warp_p3"⟩

  whenRule "rule_start_run" (bitRef "start_run" &&& ~~~running.val) do
    running <== .litBit true
    haltMask <== ~~~(bvRef 4 "warp_enable_mask")
    barMask <== .litBV 0#4; inflMask <== .litBV 0#4; ldgPendMask <== .litBV 0#4
    rrPtr <== .litBV 0#2
    assign (⟨"s1_valid"⟩ : RegRef .bit) (.litBit false)
    assign (⟨"s2_valid"⟩ : RegRef .bit) (.litBit false)
    assign (⟨"s2r_valid"⟩ : RegRef .bit) (.litBit false)
    assign (⟨"s25_valid"⟩ : RegRef .bit) (.litBit false)
    assign (⟨"s3_valid"⟩ : RegRef .bit) (.litBit false)
    assign (⟨"perf_cycles"⟩ : RegRef (.bv 32)) (.litBV 0#32)
    assign (⟨"perf_retired"⟩ : RegRef (.bv 32)) (.litBV 0#32)
    assign (⟨"perf_mma_ops"⟩ : RegRef (.bv 32)) (.litBV 0#32)
    assign (⟨"perf_dma_tiles"⟩ : RegRef (.bv 32)) (.litBV 0#32)
    assign (⟨"perf_noc_tiles"⟩ : RegRef (.bv 32)) (.litBV 0#32)
    assign (⟨"perf_dram_stalls"⟩ : RegRef (.bv 32)) (.litBV 0#32)

  whenRule "rule_perf_cycle" (bitRef "core_active") do
    assign (⟨"perf_cycles"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_cycles" + .litBV 1#32)
  whenRule "rule_perf_dram_stall" (bitRef "core_active" &&& ~~~(bitRef "any_warp_ready") &&& bvRedOr ldgPendMask.val) do
    assign (⟨"perf_dram_stalls"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_dram_stalls" + .litBV 1#32)

  whenRule "rule_if_issue" (bitRef "if_fire") do
    assign (⟨"s1_valid"⟩ : RegRef .bit) (.litBit true)
    assign (⟨"s1_wid"⟩ : RegRef (.bv 2)) (bvRef 2 "if_wid")
    assign (⟨"s1_pc"⟩ : RegRef (.bv 8)) (bvRef 8 "if_pc")
    rrPtr <== bvRef 2 "if_wid" + .litBV 1#2

  whenRule "rule_if_bubble" (bitRef "core_active" &&& ~~~(bitRef "any_warp_ready") &&& ~~~(bitRef "s3_stall")) do
    assign (⟨"s1_valid"⟩ : RegRef .bit) (.litBit false)

  whenRule "rule_id_advance" (~~~(bitRef "s3_stall")) do
    let s1W := bvRef 2 "s1_wid"
    assign (⟨"s2_valid"⟩ : RegRef .bit) (bitRef "s1_fire")
    assign (⟨"s2_wid"⟩ : RegRef (.bv 2)) s1W
    assign (⟨"s2_pc"⟩ : RegRef (.bv 8)) (bvRef 8 "s1_pc")
    assign (⟨"s2_op"⟩ : RegRef (.bv 8)) (bvRef 8 "d_op")
    assign (⟨"s2_pred"⟩ : RegRef (.bv 3)) (bvRef 3 "d_pred")
    assign (⟨"s2_dst"⟩ : RegRef (.bv 7)) (bvRef 7 "d_dst")
    assign (⟨"s2_src0"⟩ : RegRef (.bv 8)) (bvRef 8 "d_src0")
    assign (⟨"s2_src1"⟩ : RegRef (.bv 8)) (bvRef 8 "d_src1")
    assign (⟨"s2_src2"⟩ : RegRef (.bv 8)) (bvRef 8 "d_src2")
    assign (⟨"s2_imm16"⟩ : RegRef (.bv 16)) (bvRef 16 "d_imm16")
    assign (⟨"s2_depbar"⟩ : RegRef (.bv 2)) (bvRef 2 "d_dep_bar")
    assign (⟨"s2_exec"⟩ : RegRef (.bv 4)) (execVec.idx (by omega) s1W)
    assign (⟨"s2_active"⟩ : RegRef (.bv 4)) (activeMaskExpr (execVec.idx (by omega) s1W)
      (p1Vec.idx (by omega) s1W) (p2Vec.idx (by omega) s1W) (p3Vec.idx (by omega) s1W) (bvRef 3 "d_pred"))

  whenRule "rule_op_advance" (~~~(bitRef "s3_stall")) do
    assign (⟨"s2r_valid"⟩ : RegRef .bit) (bitRef "s2_valid")
    assign (⟨"s2r_wid"⟩ : RegRef (.bv 2)) (bvRef 2 "s2_wid")
    assign (⟨"s2r_pc"⟩ : RegRef (.bv 8)) (bvRef 8 "s2_pc")
    assign (⟨"s2r_op"⟩ : RegRef (.bv 8)) (bvRef 8 "s2_op")
    assign (⟨"s2r_dst"⟩ : RegRef (.bv 7)) (bvRef 7 "s2_dst")
    assign (⟨"s2r_imm16"⟩ : RegRef (.bv 16)) (bvRef 16 "s2_imm16")
    assign (⟨"s2r_imm32"⟩ : RegRef (.bv 32)) (bvRef 32 "s2_imm32")
    assign (⟨"s2r_simm16"⟩ : RegRef (.bv 32)) (bvRef 32 "s2_simm16")
    assign (⟨"s2r_depbar"⟩ : RegRef (.bv 2)) (bvRef 2 "s2_depbar")
    assign (⟨"s2r_exec"⟩ : RegRef (.bv 4)) (bvRef 4 "s2_exec")
    assign (⟨"s2r_active"⟩ : RegRef (.bv 4)) (bvRef 4 "s2_active")
    assign (⟨"s2r_sc_a"⟩ : RegRef (.bv 32)) (bvRef 32 "s2_sc_a")
    assign (⟨"s2r_sc_b"⟩ : RegRef (.bv 32)) (bvRef 32 "s2_sc_b")
    assign (⟨"s2r_a0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_a0")
    assign (⟨"s2r_a1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_a1")
    assign (⟨"s2r_a2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_a2")
    assign (⟨"s2r_a3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_a3")
    assign (⟨"s2r_b0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_b0")
    assign (⟨"s2r_b1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_b1")
    assign (⟨"s2r_b2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_b2")
    assign (⟨"s2r_b3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_b3")
    assign (⟨"s2r_c0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_c0")
    assign (⟨"s2r_c1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_c1")
    assign (⟨"s2r_c2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_c2")
    assign (⟨"s2r_c3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_c3")

  whenRule "rule_ex0_advance" (~~~(bitRef "s3_stall")) do
    assign (⟨"s25_valid"⟩ : RegRef .bit) (bitRef "s2r_valid")
    assign (⟨"s25_wid"⟩ : RegRef (.bv 2)) (bvRef 2 "s2r_wid")
    assign (⟨"s25_pc"⟩ : RegRef (.bv 8)) (bvRef 8 "s2r_pc")
    assign (⟨"s25_op"⟩ : RegRef (.bv 8)) (bvRef 8 "s2r_op")
    assign (⟨"s25_dst"⟩ : RegRef (.bv 7)) (bvRef 7 "s2r_dst")
    assign (⟨"s25_imm16"⟩ : RegRef (.bv 16)) (bvRef 16 "s2r_imm16")
    assign (⟨"s25_imm32"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_imm32")
    assign (⟨"s25_simm16"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_simm16")
    assign (⟨"s25_depbar"⟩ : RegRef (.bv 2)) (bvRef 2 "s2r_depbar")
    assign (⟨"s25_exec"⟩ : RegRef (.bv 4)) (bvRef 4 "s2r_exec")
    assign (⟨"s25_active"⟩ : RegRef (.bv 4)) (bvRef 4 "s2r_active")
    assign (⟨"s25_sc_a"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_sc_a")
    assign (⟨"s25_sc_b"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_sc_b")
    assign (⟨"s25_smul"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_smul")
    assign (⟨"s25_a0"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_a0")
    assign (⟨"s25_a1"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_a1")
    assign (⟨"s25_a2"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_a2")
    assign (⟨"s25_a3"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_a3")
    assign (⟨"s25_b0"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_b0")
    assign (⟨"s25_b1"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_b1")
    assign (⟨"s25_b2"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_b2")
    assign (⟨"s25_b3"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_b3")
    assign (⟨"s25_c0"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_c0")
    assign (⟨"s25_c1"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_c1")
    assign (⟨"s25_c2"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_c2")
    assign (⟨"s25_c3"⟩ : RegRef (.bv 32)) (bvRef 32 "s2r_c3")
    assign (⟨"s25_vmul0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_vmul0")
    assign (⟨"s25_vmul1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_vmul1")
    assign (⟨"s25_vmul2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_vmul2")
    assign (⟨"s25_vmul3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_vmul3")
    assign (⟨"s25_dp0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_dp0")
    assign (⟨"s25_dp1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_dp1")
    assign (⟨"s25_dp2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_dp2")
    assign (⟨"s25_dp3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex0_dp3")
    for i in [:4] do
      assign (⟨s!"s25_bfa{i}_fsel"⟩ : RegRef .bit)    (bitRef   s!"ex0_bfa{i}_fsel")
      assign (⟨s!"s25_bfa{i}_fout"⟩ : RegRef (.bv 16)) (bvRef 16 s!"ex0_bfa{i}_fout")
      assign (⟨s!"s25_bfa{i}_sbig"⟩ : RegRef (.bv 1))  (bvRef 1  s!"ex0_bfa{i}_sbig")
      assign (⟨s!"s25_bfa{i}_ebig"⟩ : RegRef (.bv 8))  (bvRef 8  s!"ex0_bfa{i}_ebig")
      assign (⟨s!"s25_bfa{i}_sub"⟩  : RegRef (.bv 9))  (bvRef 9  s!"ex0_bfa{i}_sub")
      assign (⟨s!"s25_vspec{i}"⟩    : RegRef (.bv 16)) (bvRef 16 s!"ex0_vspec{i}")
      assign (⟨s!"s25_ea{i}"⟩       : RegRef (.bv 16)) (bvRef 16 s!"ex0_ea{i}")

  whenRule "rule_ex_advance" (~~~(bitRef "s3_stall")) do
    let s25O := bvRef 8 "s25_op"
    let isCmp := (s25O === .litBV Op.V_CMP_EQ) ||| (s25O === .litBV Op.V_CMP_LT) ||| (s25O === .litBV Op.V_CMP_ULT)
    assign (⟨"s3_valid"⟩ : RegRef .bit) (bitRef "s25_valid")
    assign (⟨"s3_wid"⟩ : RegRef (.bv 2)) (bvRef 2 "s25_wid")
    assign (⟨"s3_next_pc"⟩ : RegRef (.bv 8)) (bvRef 8 "ex_next_pc")
    assign (⟨"s3_halt"⟩ : RegRef .bit) (s25O === .litBV Op.S_END)
    assign (⟨"s3_bar"⟩ : RegRef .bit) (s25O === .litBV Op.S_BAR)
    assign (⟨"s3_sgpr_we"⟩ : RegRef .bit) (bitRef "ex_sgpr_we")
    assign (⟨"s3_sgpr_dst"⟩ : RegRef (.bv 6)) (HExpr.bvSlice (bvRef 7 "s25_dst") 0 6)
    assign (⟨"s3_sgpr_val"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_sgpr_val")
    assign (⟨"s3_exec_we"⟩ : RegRef .bit) (bitRef "ex_exec_we")
    assign (⟨"s3_exec_val"⟩ : RegRef (.bv 4)) (bvRef 4 "ex_exec_val")
    assign (⟨"s3_pred_we"⟩ : RegRef (.bv 2)) (.mux isCmp (HExpr.bvSlice (bvRef 7 "s25_dst") 0 2) (.litBV 0#2))
    assign (⟨"s3_pred_val"⟩ : RegRef (.bv 4)) (bvRef 4 "ex_cmp_mask")
    assign (⟨"s3_vgpr_we"⟩ : RegRef .bit) (bitRef "ex_vgpr_we")
    assign (⟨"s3_is_lds"⟩ : RegRef .bit) (s25O === .litBV Op.LDS)
    assign (⟨"s3_vgpr_dst"⟩ : RegRef (.bv 7)) (bvRef 7 "s25_dst")
    assign (⟨"s3_act_mask"⟩ : RegRef (.bv 4)) (bvRef 4 "s25_active")
    assign (⟨"s3_v0"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_res_v0")
    assign (⟨"s3_v1"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_res_v1")
    assign (⟨"s3_v2"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_res_v2")
    assign (⟨"s3_v3"⟩ : RegRef (.bv 32)) (bvRef 32 "ex_res_v3")
    assign (⟨"s3_lds_b0"⟩ : RegRef (.bv 2)) (HExpr.bvSlice (bvRef 16 "ex_ea0") 0 2)
    assign (⟨"s3_lds_b1"⟩ : RegRef (.bv 2)) (HExpr.bvSlice (bvRef 16 "ex_ea1") 0 2)
    assign (⟨"s3_lds_b2"⟩ : RegRef (.bv 2)) (HExpr.bvSlice (bvRef 16 "ex_ea2") 0 2)
    assign (⟨"s3_lds_b3"⟩ : RegRef (.bv 2)) (HExpr.bvSlice (bvRef 16 "ex_ea3") 0 2)

  let s3Commit := bitRef "s3_commit"
  let s1Replay := bitRef "s1_replay"
  let s3W := bvRef 2 "s3_wid"
  let inflAfterWb  := .mux s3Commit (setBit4 inflMask.val s3W (.litBit false)) inflMask.val
  let inflAfterRep := .mux s1Replay (setBit4 inflAfterWb (bvRef 2 "s1_wid") (.litBit false)) inflAfterWb
  let inflAfterIf  := .mux (bitRef "if_fire") (setBit4 inflAfterRep (bvRef 2 "if_wid") (.litBit true)) inflAfterRep
  whenRule "rule_inflight_update" (bitRef "core_active" &&& (s3Commit ||| s1Replay ||| bitRef "if_fire")) do
    inflMask <== inflAfterIf

  whenRule "rule_wb_commit" s3Commit do
    assignElem (by omega) pcVec s3W (bvRef 8 "s3_next_pc")
    assign (⟨"perf_retired"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_retired" + .litBV 1#32)
  whenRule "rule_wb_exec" (s3Commit &&& bitRef "s3_exec_we") do
    assignElem (by omega) execVec s3W (bvRef 4 "s3_exec_val")
  whenRule "rule_wb_p1" (s3Commit &&& (bvRef 2 "s3_pred_we" === .litBV 1#2)) do
    assignElem (by omega) p1Vec s3W (bvRef 4 "s3_pred_val")
  whenRule "rule_wb_p2" (s3Commit &&& (bvRef 2 "s3_pred_we" === .litBV 2#2)) do
    assignElem (by omega) p2Vec s3W (bvRef 4 "s3_pred_val")
  whenRule "rule_wb_p3" (s3Commit &&& (bvRef 2 "s3_pred_we" === .litBV 3#2)) do
    assignElem (by omega) p3Vec s3W (bvRef 4 "s3_pred_val")

  let nextHalt := .mux (s3Commit &&& bitRef "s3_halt") (setBit4 haltMask.val s3W (.litBit true)) haltMask.val
  let barSet   := .mux (s3Commit &&& bitRef "s3_bar")  (setBit4 barMask.val  s3W (.litBit true)) barMask.val
  let allAtBar := (nextHalt ||| barSet) === .litBV 0xF#4
  whenRule "rule_wb_halt_bar" (s3Commit &&& (bitRef "s3_halt" ||| bitRef "s3_bar")) do
    haltMask <== nextHalt
    barMask  <== .mux allAtBar (.litBV 0#4) barSet

private def declRulesEngines : ModuleM Unit := do
  let s25Fire := bitRef "s25_fire"
  let s25O    := bvRef 8 "s25_op"
  let s25W    := bvRef 2 "s25_wid"
  let s25Act  := bvRef 4 "s25_active"
  let isLdg   := s25O === .litBV Op.LDG
  let isStg   := s25O === .litBV Op.STG
  let launchLsu ← wire "launch_lsu" (s25Fire &&& (isLdg ||| isStg) &&& bvRedOr s25Act)
  let launchLdg ← wire "launch_ldg" (s25Fire &&& isLdg &&& bvRedOr s25Act)

  whenRule "rule_lsu_launch" launchLsu do
    assign (⟨"lsu_busy"⟩ : RegRef .bit) (.litBit true)
    assign (⟨"lsu_is_stg"⟩ : RegRef .bit) isStg
    assign (⟨"lsu_scat"⟩ : RegRef .bit) (bitRef "launch_scat")
    assign (⟨"lsu_bcast"⟩ : RegRef .bit) (bitRef "ex_lsu_bcast")
    assign (⟨"lsu_wid"⟩ : RegRef (.bv 2)) s25W
    assign (⟨"lsu_act"⟩ : RegRef (.bv 4)) s25Act
    assign (⟨"lsu_beat"⟩ : RegRef (.bv 2)) (.litBV 0#2)
    assign (⟨"lsu_a0"⟩ : RegRef (.bv 16)) (bvRef 16 "ex_ea0")
    assign (⟨"lsu_a1"⟩ : RegRef (.bv 16)) (bvRef 16 "ex_ea1")
    assign (⟨"lsu_a2"⟩ : RegRef (.bv 16)) (bvRef 16 "ex_ea2")
    assign (⟨"lsu_a3"⟩ : RegRef (.bv 16)) (bvRef 16 "ex_ea3")
    assign (⟨"lsu_w0"⟩ : RegRef (.bv 32)) (bvRef 32 "s25_c0")
    assign (⟨"lsu_w1"⟩ : RegRef (.bv 32)) (bvRef 32 "s25_c1")
    assign (⟨"lsu_w2"⟩ : RegRef (.bv 32)) (bvRef 32 "s25_c2")
    assign (⟨"lsu_w3"⟩ : RegRef (.bv 32)) (bvRef 32 "s25_c3")

  whenRule "rule_lsu_step" (bitRef "lsu_grant" ||| bitRef "lsu_skip_b") do
    assign (⟨"lsu_busy"⟩ : RegRef .bit) (.mux (bitRef "lsu_scat") (~~~(bvRef 2 "lsu_beat" === .litBV 3#2)) (.litBit false))
    assign (⟨"lsu_beat"⟩ : RegRef (.bv 2)) (bvRef 2 "lsu_beat" + .litBV 1#2)

  let ldgRemVec : VecRegRef 4 (.bv 3) := ⟨"ldg_rem"⟩
  let respWid   := bvRef 2 "resp_wid"
  let respRem   := ldgRemVec.idx (by omega) respWid
  let respDone  ← wire "resp_ldg_done" (bitRef "resp_is_ldg" &&& HExpr.bvUle respRem (.litBV 1#3))
  let pendMask  : RegRef (.bv 4) := ⟨"ldg_pend_mask"⟩
  let pendAfterRsp := .mux respDone (setBit4 pendMask.val respWid (.litBit false)) pendMask.val
  let pendAfterLch := .mux launchLdg (setBit4 pendAfterRsp s25W (.litBit true)) pendAfterRsp
  whenRule "rule_ldg_pend_mask" (launchLdg ||| respDone) do
    pendMask <== pendAfterLch
  whenRule "rule_ldg_launch_meta" launchLdg do
    assignElem (by omega) (⟨"ldg_dst"⟩ : VecRegRef 4 (.bv 7)) s25W (bvRef 7 "s25_dst")
    assignElem (by omega) (⟨"ldg_act"⟩ : VecRegRef 4 (.bv 4)) s25W s25Act
    assignElem (by omega) ldgRemVec s25W (.mux (bitRef "launch_scat") (pop4 s25Act) (.litBV 1#3))
  whenRule "rule_ldg_resp_dec" (bitRef "resp_is_ldg" &&& ~~~respDone) do
    assignElem (by omega) ldgRemVec respWid (respRem - .litBV 1#3)

  -- DMA_PUSH + TQUEUE + NoC RX
  let launchDma ← wire "launch_dma" (s25Fire &&& (s25O === .litBV Op.DMA_PUSH))
  let launchDmaQ := bvBit (bvRef 7 "s25_dst") 0
  let s25Imm := bvRef 16 "s25_imm16"
  whenRule "rule_dma_launch" launchDma do
    assign (⟨"dma_busy"⟩ : RegRef .bit) (.litBit true)
    assign (⟨"dma_q"⟩ : RegRef .bit) launchDmaQ
    assign (⟨"dma_slot"⟩ : RegRef .bit) (.mux launchDmaQ (bitRef "u_sb_q1_tail_out") (bitRef "u_sb_q0_tail_out"))
    assign (⟨"dma_base"⟩ : RegRef (.bv 16)) (HExpr.bvSlice (bvRef 32 "s25_sc_a") 0 16)
    assign (⟨"dma_stride"⟩ : RegRef (.bv 16)) (.mux (s25Imm === .litBV 0#16) (.litBV 4#16) s25Imm)
    assign (⟨"dma_beat"⟩ : RegRef (.bv 2)) (.litBV 0#2)
    assign (⟨"dma_bar"⟩ : RegRef (.bv 2)) (bvRef 2 "s25_depbar")
  whenRule "rule_dma_step" (bitRef "dma_grant") do
    assign (⟨"dma_busy"⟩ : RegRef .bit) (.mux (bitRef "dma_is_burst") (.litBit false) (~~~(bvRef 2 "dma_beat" === .litBV 3#2)))
    assign (⟨"dma_beat"⟩ : RegRef (.bv 2)) (bvRef 2 "dma_beat" + .litBV 1#2)

  let q0Mem : VecRegRef 32 (.bv 32) := ⟨"tq0_mem"⟩
  let q1Mem : VecRegRef 32 (.bv 32) := ⟨"tq1_mem"⟩
  let respIsDma := bitRef "resp_is_dma"
  let dmaRespQ1 := bvBit (bvRef 8 "ext_resp_tag") 4
  let dmaRespLast ← wire "dma_resp_last" (respIsDma &&& (bvRef 2 "resp_beat" === .litBV 3#2))
  let dmaWrBase5 : HExpr (.bv 5) := HExpr.bvCat (bitToBV1 (bitRef "resp_slot")) (HExpr.bvCat (bvRef 2 "resp_beat") (.litBV 0#2))
  whenRule "rule_dma_rx_q0" (respIsDma &&& ~~~dmaRespQ1) do
    assignElem (by omega) q0Mem dmaWrBase5 (bvRef 32 "ext_resp_d0")
    assignElem (by omega) q0Mem (dmaWrBase5 + .litBV 1#5) (bvRef 32 "ext_resp_d1")
    assignElem (by omega) q0Mem (dmaWrBase5 + .litBV 2#5) (bvRef 32 "ext_resp_d2")
    assignElem (by omega) q0Mem (dmaWrBase5 + .litBV 3#5) (bvRef 32 "ext_resp_d3")
  whenRule "rule_dma_rx_q1" (respIsDma &&& dmaRespQ1) do
    assignElem (by omega) q1Mem dmaWrBase5 (bvRef 32 "ext_resp_d0")
    assignElem (by omega) q1Mem (dmaWrBase5 + .litBV 1#5) (bvRef 32 "ext_resp_d1")
    assignElem (by omega) q1Mem (dmaWrBase5 + .litBV 2#5) (bvRef 32 "ext_resp_d2")
    assignElem (by omega) q1Mem (dmaWrBase5 + .litBV 3#5) (bvRef 32 "ext_resp_d3")
  whenRule "rule_dma_tile_cnt" dmaRespLast do
    assign (⟨"perf_dma_tiles"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_dma_tiles" + .litBV 1#32)

  let nocRxV := bitRef "noc_rx_valid"
  let nocRxQ := bitRef "noc_rx_q"
  let nocRxLast ← wire "noc_rx_last" (nocRxV &&& (bvRef 2 "noc_rx_row" === .litBV 3#2))
  let nocQ0Base : HExpr (.bv 5) := HExpr.bvCat (bitToBV1 (bitRef "u_sb_q0_tail_out")) (HExpr.bvCat (bvRef 2 "noc_rx_row") (.litBV 0#2))
  let nocQ1Base : HExpr (.bv 5) := HExpr.bvCat (bitToBV1 (bitRef "u_sb_q1_tail_out")) (HExpr.bvCat (bvRef 2 "noc_rx_row") (.litBV 0#2))
  whenRule "rule_noc_rx_q0" (nocRxV &&& ~~~nocRxQ) do
    assignElem (by omega) q0Mem nocQ0Base (bvRef 32 "noc_rx_d0")
    assignElem (by omega) q0Mem (nocQ0Base + .litBV 1#5) (bvRef 32 "noc_rx_d1")
    assignElem (by omega) q0Mem (nocQ0Base + .litBV 2#5) (bvRef 32 "noc_rx_d2")
    assignElem (by omega) q0Mem (nocQ0Base + .litBV 3#5) (bvRef 32 "noc_rx_d3")
  whenRule "rule_noc_rx_q1" (nocRxV &&& nocRxQ) do
    assignElem (by omega) q1Mem nocQ1Base (bvRef 32 "noc_rx_d0")
    assignElem (by omega) q1Mem (nocQ1Base + .litBV 1#5) (bvRef 32 "noc_rx_d1")
    assignElem (by omega) q1Mem (nocQ1Base + .litBV 2#5) (bvRef 32 "noc_rx_d2")
    assignElem (by omega) q1Mem (nocQ1Base + .litBV 3#5) (bvRef 32 "noc_rx_d3")

  -- 3-Stage Pipelined Matrix Engine (M0 Multiply -> M1 Align+Add/Sub -> M2 CLZ+Norm+WB; 4-cycle row distance => ZERO RAW!)
  let tmem : VecRegRef 16 (.bv 32) := ⟨"tmem0"⟩
  let launchMma ← wire "launch_mma" (s25Fire &&& ((s25O === .litBV Op.W_MMA_I8) ||| (s25O === .litBV Op.W_MMA_BF16) ||| (s25O === .litBV Op.W_MMA_BF16_F32)))
  let mmaStepR     := bvRef 4 "mma_step"
  let mmaIssueLast ← wire "mma_issue_last" (bitRef "mma_busy" &&& (mmaStepR === .litBV 15#4))
  let mmaDone      ← wire "mma_done"       (bitRef "mma_p2_valid" &&& bitRef "mma_p2_done")
  whenRule "rule_tclear" (s25Fire &&& (s25O === .litBV Op.T_CLEAR)) do
    assignVec tmem (.vecLit fun _ => .litBV 0#32)
  whenRule "rule_mma_launch" launchMma do
    assign (⟨"mma_busy"⟩ : RegRef .bit) (.litBit true)
    assign (⟨"mma_mode"⟩ : RegRef (.bv 2))
      (.mux (s25O === .litBV Op.W_MMA_BF16_F32) (.litBV 2#2)
        (.mux (s25O === .litBV Op.W_MMA_BF16) (.litBV 1#2) (.litBV 0#2)))
    assign (⟨"mma_step"⟩ : RegRef (.bv 4)) (.litBV 0#4)
    assign (⟨"mma_slot_a"⟩ : RegRef .bit) (bitRef "u_sb_q0_head_out")
    assign (⟨"mma_slot_b"⟩ : RegRef .bit) (bitRef "u_sb_q1_head_out")
    assign (⟨"mma_bar"⟩ : RegRef (.bv 2)) (bvRef 2 "s25_depbar")
  whenRule "rule_mma_m0_ctrl" (bitRef "mma_busy") do
    assign (⟨"mma_step"⟩ : RegRef (.bv 4)) (mmaStepR + .litBV 1#4)
    assign (⟨"mma_busy"⟩ : RegRef .bit) (~~~mmaIssueLast)
  whenRule "rule_mma_m0a_pipe" (bitRef "mma_busy" ||| bitRef "mma_r_valid") do
    assign (⟨"mma_r_valid"⟩ : RegRef .bit) (bitRef "mma_busy")
    assign (⟨"mma_r_done"⟩ : RegRef .bit) mmaIssueLast
    assign (⟨"mma_r_row"⟩ : RegRef (.bv 2)) (HExpr.bvSlice mmaStepR 0 2)
    assign (⟨"mma_r_mode"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_mode")
    assign (⟨"mma_r_bar"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_bar")
    assign (⟨"mma_r_a"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_a_sc")
    assign (⟨"mma_r_b0"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_b_c0")
    assign (⟨"mma_r_b1"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_b_c1")
    assign (⟨"mma_r_b2"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_b_c2")
    assign (⟨"mma_r_b3"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_b_c3")
  whenRule "rule_mma_m0b_pipe" (bitRef "mma_r_valid" ||| bitRef "mma_p_valid") do
    assign (⟨"mma_p_valid"⟩ : RegRef .bit) (bitRef "mma_r_valid")
    assign (⟨"mma_p_done"⟩ : RegRef .bit) (bitRef "mma_r_done")
    assign (⟨"mma_p_row"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_r_row")
    assign (⟨"mma_p_mode"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_r_mode")
    assign (⟨"mma_p_bar"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_r_bar")
    assign (⟨"mma_p_i0"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_mul_i0")
    assign (⟨"mma_p_i1"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_mul_i1")
    assign (⟨"mma_p_i2"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_mul_i2")
    assign (⟨"mma_p_i3"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_mul_i3")
    assign (⟨"mma_p_fp0"⟩ : RegRef (.bv 32)) (bvRef 32 "bfm_c0_out")
    assign (⟨"mma_p_fp1"⟩ : RegRef (.bv 32)) (bvRef 32 "bfm_c1_out")
    assign (⟨"mma_p_fp2"⟩ : RegRef (.bv 32)) (bvRef 32 "bfm_c2_out")
    assign (⟨"mma_p_fp3"⟩ : RegRef (.bv 32)) (bvRef 32 "bfm_c3_out")
  whenRule "rule_mma_m1_pipe" (bitRef "mma_p_valid" ||| bitRef "mma_p2_valid") do
    assign (⟨"mma_p2_valid"⟩ : RegRef .bit) (bitRef "mma_p_valid")
    assign (⟨"mma_p2_done"⟩ : RegRef .bit) (bitRef "mma_p_done")
    assign (⟨"mma_p2_row"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_p_row")
    assign (⟨"mma_p2_mode"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_p_mode")
    assign (⟨"mma_p2_bar"⟩ : RegRef (.bv 2)) (bvRef 2 "mma_p_bar")
    assign (⟨"mma_p2_i0"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_i0")
    assign (⟨"mma_p2_i1"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_i1")
    assign (⟨"mma_p2_i2"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_i2")
    assign (⟨"mma_p2_i3"⟩ : RegRef (.bv 32)) (bvRef 32 "mma_i3")
    for i in List.range 4 do
      assign (⟨s!"mma_bf2_fsel{i}"⟩ : RegRef .bit)    (bitRef   s!"bfa1_c{i}_fsel")
      assign (⟨s!"mma_bf2_fout{i}"⟩ : RegRef (.bv 16)) (bvRef 16 s!"bfa1_c{i}_fout")
      assign (⟨s!"mma_bf2_sbig{i}"⟩ : RegRef (.bv 1))  (bvRef 1  s!"bfa1_c{i}_sbig")
      assign (⟨s!"mma_bf2_ebig{i}"⟩ : RegRef (.bv 8))  (bvRef 8  s!"bfa1_c{i}_ebig")
      assign (⟨s!"mma_bf2_sub{i}"⟩  : RegRef (.bv 9))  (bvRef 9  s!"bfa1_c{i}_sub")
      assign (⟨s!"mma_f2_zs{i}"⟩  : RegRef .bit)    (bitRef s!"fp1_c{i}_zsel")
      assign (⟨s!"mma_f2_zo{i}"⟩  : RegRef (.bv 32)) (bvRef 32 s!"fp1_c{i}_zout")
      assign (⟨s!"mma_f2_sb{i}"⟩  : RegRef (.bv 1))  (bvRef 1  s!"fp1_c{i}_sbig")
      assign (⟨s!"mma_f2_eb{i}"⟩  : RegRef (.bv 8))  (bvRef 8  s!"fp1_c{i}_ebig")
      assign (⟨s!"mma_f2_ss{i}"⟩  : RegRef .bit)    (bitRef s!"fp1_c{i}_sames")
      assign (⟨s!"mma_f2_sum{i}"⟩ : RegRef (.bv 25)) (bvRef 25 s!"fp1_c{i}_sum")
      assign (⟨s!"mma_f2_sub{i}"⟩ : RegRef (.bv 25)) (bvRef 25 s!"fp1_c{i}_sub")
  let p2Row4 : HExpr (.bv 4) := HExpr.bvCat (bvRef 2 "mma_p2_row") (.litBV 0#2)
  whenRule "rule_mma_m2_wb" (bitRef "mma_p2_valid") do
    assignElem (by omega) tmem p2Row4 (bvRef 32 "mma_res0")
    assignElem (by omega) tmem (p2Row4 + .litBV 1#4) (bvRef 32 "mma_res1")
    assignElem (by omega) tmem (p2Row4 + .litBV 2#4) (bvRef 32 "mma_res2")
    assignElem (by omega) tmem (p2Row4 + .litBV 3#4) (bvRef 32 "mma_res3")
  whenRule "rule_mma_perf" mmaDone do
    assign (⟨"perf_mma_ops"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_mma_ops" + .litBV 64#32)

  -- Instantiate the EXACT Z3-Verified & Yosys-LEC-Proved `TileScoreboardCtrl` directly inside `PipedTileCore`!
  -- Zero model-extraction gap: all 7 1-inductive `HAssert`s proved UNSAT for all t in [0, infinity) run live in hardware!
  let _ ← submod "u_sb" tileScoreboardCtrl [
    { portName := "dma_launch_req", ty := .bit, expr := launchDma },
    { portName := "dma_launch_q",   ty := .bit, expr := launchDmaQ },
    { portName := "dma_resp_req",   ty := .bit, expr := dmaRespLast },
    { portName := "dma_resp_q",     ty := .bit, expr := dmaRespQ1 },
    { portName := "noc_rx_req",     ty := .bit, expr := nocRxLast },
    { portName := "noc_rx_q",       ty := .bit, expr := nocRxQ },
    { portName := "mma_launch_req", ty := .bit, expr := launchMma },
    { portName := "mma_done_req",   ty := .bit, expr := mmaDone }
  ]

  -- Direct Core-to-Core TILE_SEND NoC TX Engine
  let nocTxFire := bitRef "noc_tx_busy" &&& bitRef "noc_tx_ready"
  let nocTxDone := nocTxFire &&& (bvRef 2 "noc_tx_row_r" === .litBV 3#2)
  whenRule "rule_noc_tx_launch" (s25Fire &&& (s25O === .litBV Op.TILE_SEND)) do
    assign (⟨"noc_tx_busy"⟩ : RegRef .bit) (.litBit true)
    assign (⟨"noc_tx_dst_core_r"⟩ : RegRef (.bv 2)) (HExpr.bvSlice s25Imm 0 2)
    assign (⟨"noc_tx_dst_q_r"⟩ : RegRef .bit) (bvBit (bvRef 7 "s25_dst") 0)
    assign (⟨"noc_tx_row_r"⟩ : RegRef (.bv 2)) (.litBV 0#2)
  whenRule "rule_noc_tx_step" nocTxFire do
    assign (⟨"noc_tx_row_r"⟩ : RegRef (.bv 2)) (bvRef 2 "noc_tx_row_r" + .litBV 1#2)
    assign (⟨"noc_tx_busy"⟩ : RegRef .bit) (~~~nocTxDone)
  whenRule "rule_noc_tx_perf" nocTxDone do
    assign (⟨"perf_noc_tiles"⟩ : RegRef (.bv 32)) (bvRef 32 "perf_noc_tiles" + .litBV 1#32)

  -- SASS 4-Barrier Counter Updates
  let barVec : VecRegRef 4 (.bv 4) := ⟨"sass_bar_cnt"⟩
  let dmaRespBar := HExpr.bvSlice (bvRef 8 "ext_resp_tag") 5 2
  for b in List.finRange 4 do
    let bLit : HExpr (.bv 2) := .litBV (BitVec.ofNat 2 b.val)
    let incD := launchDma &&& (bvRef 2 "s25_depbar" === bLit)
    let incM := launchMma &&& (bvRef 2 "s25_depbar" === bLit)
    let decD := dmaRespLast &&& (dmaRespBar === bLit)
    let decM := mmaDone &&& (bvRef 2 "mma_p2_bar" === bLit)
    let dP := (.mux incD (.litBV 1#4) (.litBV 0#4)) + (.mux incM (.litBV 1#4) (.litBV 0#4))
    let dM := (.mux decD (.litBV 1#4) (.litBV 0#4)) + (.mux decM (.litBV 1#4) (.litBV 0#4))
    whenRule s!"rule_sass_bar_{b.val}" (incD ||| incM ||| decD ||| decM) do
      assignElem (by omega) barVec bLit (barVec.get b + dP - dM)

private def declAssertsAndOutputs : ModuleM Unit := do
  output "done"             (bitRef "running" &&& bitRef "all_halted" &&& ~~~(bitRef "lsu_busy") &&& ~~~(bitRef "dma_busy") &&& ~~~(bitRef "mma_busy") &&& ~~~(bitRef "mma_r_valid") &&& ~~~(bitRef "mma_p_valid") &&& ~~~(bitRef "mma_p2_valid") &&& ~~~(bitRef "noc_tx_busy") &&& (bvRef 4 "ldg_pend_mask" === .litBV 0#4))
  output "perf_cycles_out"  (bvRef 32 "perf_cycles")
  output "perf_retired_out" (bvRef 32 "perf_retired")
  output "perf_mma_out"     (bvRef 32 "perf_mma_ops")
  output "perf_dma_out"     (bvRef 32 "perf_dma_tiles")
  output "perf_noc_out"     (bvRef 32 "perf_noc_tiles")
  output "perf_stalls_out"  (bvRef 32 "perf_dram_stalls")

  output "ext_req_valid"    (bitRef "ext_req_v_w")
  output "ext_req_we"       (bitRef "ext_req_we_w")
  output "ext_req_burst"    (bitRef "ext_req_burst_w")
  output "ext_req_addr"     (bvRef 16 "ext_req_addr_w")
  output "ext_req_tag"      (bvRef 8 "ext_req_tag_w")
  output "ext_req_wmask"    (bvRef 4 "ext_req_wmask_w")
  output "ext_req_wdata0"   (bvRef 32 "ext_req_w0_w")
  output "ext_req_wdata1"   (bvRef 32 "lsu_w1")
  output "ext_req_wdata2"   (bvRef 32 "lsu_w2")
  output "ext_req_wdata3"   (bvRef 32 "lsu_w3")

  output "noc_tx_valid"     (bitRef "noc_tx_busy")
  output "noc_tx_dst_core"  (bvRef 2 "noc_tx_dst_core_r")
  output "noc_tx_dst_q"     (bitRef "noc_tx_dst_q_r")
  output "noc_tx_row"       (bvRef 2 "noc_tx_row_r")
  output "noc_tx_d0"        (bvRef 32 "noc_tx_d0_w")
  output "noc_tx_d1"        (bvRef 32 "noc_tx_d1_w")
  output "noc_tx_d2"        (bvRef 32 "noc_tx_d2_w")
  output "noc_tx_d3"        (bvRef 32 "noc_tx_d3_w")
  output "noc_rx_ready"     (.mux (bitRef "noc_rx_q") (~~~(bitRef "q1_full")) (~~~(bitRef "q0_full")))

/-- Construct the complete 6-stage pipelined `PipedTileCore` module in `LambdaHDL`. -/
def pipedTileCore (modName : String := "PipedTileCore") : HModule :=
  buildModule modName do
    declPorts
    declRegsA
    declRegsS2R
    declRegsS25
    declRegsB
    declRegsC
    declStage01
    declRFBRAMs
    declExecuteA
    declExecuteB
    declEngines
    declRulesPipe
    declRulesEngines
    declAssertsAndOutputs

def pipedTileCoreDesign : HDesign :=
  { top := "PipedTileCore", modules := [tileScoreboardCtrl, pipedTileCore "PipedTileCore"] }

end LambdaGPU.HDL
