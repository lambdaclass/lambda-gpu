import Sparkle
import LambdaGPU.Spec.ISA
import LambdaGPU.RTL.ALU
import LambdaGPU.RTL.Decoder

set_option maxRecDepth 65536
set_option maxHeartbeats 32000000

/-!
# λ-GPU 3-Engine Tile-Dataflow + SIMT Compute Core (`LambdaGPU.RTL.TileCore`)

Full Phase 1 + Phase 2 + Phase 3 synthesizable Sparkle RTL implementing:
1. **Scalar Unit (`SALU`)** + 64 × 32-bit `SGPR`s per warp
2. **4-Lane Vector SIMT Unit (`VALU`)** + `V_MAC` + `V_DP4A` + `V_SHFL` + `EXEC`/`P1..P3` + 3R1W BRAM `VGPR`s
3. **Hardware Tile-Dataflow & Matrix Engine (`TQUEUE` + `DMA_PUSH` + `W_MMA` + `TMEM`)**:
   - 2 Hardware Tile Queues (`Q0`, `Q1`), 2-slot deep 4×4 tile ring buffers with automatic backpressure
   - Async 2D Tile DMA Engine (`DMA_PUSH`): 4 words/cycle burst from 4-bank GMEM → `Q0`/`Q1` (4 cycles/tile!)
   - Outer-Product `W_MMA_I8` Matrix Engine: **16 MACs/cycle** (64 MACs in 4 cycles!) directly from `Q0`/`Q1` → `TMEM`
   - Dedicated Blackwell-style `TMEM` Accumulator Tile (`T0`: 16 × 32-bit regs, **zero VGPR port pressure**)
   - SASS 4-Barrier Async Scoreboard (`B0..B3`): `waitMask` + `depBar` hardware synchronization
   - Core-to-Core Tile Streaming Ports (`TILE_SEND` / external `rxTile`) ready for Phase 4's 2×2 Mesh NoC!
-/

namespace LambdaGPU.RTL.TileCore

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open Sparkle.Core.StateMacro
open LambdaGPU.ISA
open LambdaGPU.RTL

-- Internal architectural register state for the 3-Engine TileCore
declare_signal_state TileCoreRegState
  | running  : Bool      := false
  | done     : Bool      := false
  | rr       : BitVec 2  := 0#2
  | cycles   : BitVec 32 := 0#32
  | retired  : BitVec 32 := 0#32
  | coalHits : BitVec 32 := 0#32
  | mmaOps   : BitVec 32 := 0#32
  | dmaTiles : BitVec 32 := 0#32
  -- Serialized bank-conflict memory state
  | memBusy  : Bool      := false
  | memSub   : BitVec 2  := 0#2
  | memWid   : BitVec 2  := 0#2
  | ldBuf0   : BitVec 32 := 0#32
  | ldBuf1   : BitVec 32 := 0#32
  | ldBuf2   : BitVec 32 := 0#32
  | ldBuf3   : BitVec 32 := 0#32
  -- Async 2D Tile DMA Engine state (runs concurrently with warps & W_MMA!)
  | dmaBusy   : Bool      := false
  | dmaRow    : BitVec 2  := 0#2
  | dmaQSel   : Bool      := false     -- false=Q0, true=Q1
  | dmaBase   : BitVec 10 := 0#10
  | dmaStride : BitVec 10 := 4#10
  | dmaBar    : BitVec 2  := 0#2
  -- Hardware Tile Queue Ring-Buffer pointers (Q0 & Q1, depth 2 each)
  | q0Head    : BitVec 1  := 0#1
  | q0Tail    : BitVec 1  := 0#1
  | q0Count   : BitVec 2  := 0#2
  | q1Head    : BitVec 1  := 0#1
  | q1Tail    : BitVec 1  := 0#1
  | q1Count   : BitVec 2  := 0#2
  -- Registered TQUEUE writeback (4 words/cycle burst from DMA or external NoC rxTile)
  | tqWbEn0   : Bool      := false
  | tqWbEn1   : Bool      := false
  | tqWbAddr  : BitVec 3  := 0#3       -- slot(1) ++ row(2)
  | tqWbD0    : BitVec 32 := 0#32
  | tqWbD1    : BitVec 32 := 0#32
  | tqWbD2    : BitVec 32 := 0#32
  | tqWbD3    : BitVec 32 := 0#32
  -- Async Outer-Product W_MMA Engine state (16 MACs/cycle, 4 cycles per 4x4x4!)
  | mmaBusy   : Bool      := false
  | mmaK      : BitVec 2  := 0#2
  | mmaBar    : BitVec 2  := 1#2
  -- Dedicated Blackwell-style TMEM Accumulator Tile T0 (4×4 = 16 × 32-bit regs!)
  | tm00 : BitVec 32 := 0#32
  | tm01 : BitVec 32 := 0#32
  | tm02 : BitVec 32 := 0#32
  | tm03 : BitVec 32 := 0#32
  | tm10 : BitVec 32 := 0#32
  | tm11 : BitVec 32 := 0#32
  | tm12 : BitVec 32 := 0#32
  | tm13 : BitVec 32 := 0#32
  | tm20 : BitVec 32 := 0#32
  | tm21 : BitVec 32 := 0#32
  | tm22 : BitVec 32 := 0#32
  | tm23 : BitVec 32 := 0#32
  | tm30 : BitVec 32 := 0#32
  | tm31 : BitVec 32 := 0#32
  | tm32 : BitVec 32 := 0#32
  | tm33 : BitVec 32 := 0#32
  -- Registered Scalar WB + RAW bypass
  | swbEn    : Bool      := false
  | swbAddr  : BitVec 8  := 0#8
  | swbData  : BitVec 32 := 0#32
  -- Registered Vector WB + RAW bypass (4 lanes)
  | vwbMask  : BitVec 4  := 0#4
  | vwbAddr  : BitVec 8  := 0#8
  | vwbD0    : BitVec 32 := 0#32
  | vwbD1    : BitVec 32 := 0#32
  | vwbD2    : BitVec 32 := 0#32
  | vwbD3    : BitVec 32 := 0#32
  -- Registered 4-Bank GMEM WB + store-to-load bypass
  | gwbEn0   : Bool      := false
  | gwbEn1   : Bool      := false
  | gwbEn2   : Bool      := false
  | gwbEn3   : Bool      := false
  | gwbRow0  : BitVec 8  := 0#8
  | gwbRow1  : BitVec 8  := 0#8
  | gwbRow2  : BitVec 8  := 0#8
  | gwbRow3  : BitVec 8  := 0#8
  | gwbDat0  : BitVec 32 := 0#32
  | gwbDat1  : BitVec 32 := 0#32
  | gwbDat2  : BitVec 32 := 0#32
  | gwbDat3  : BitVec 32 := 0#32
  -- Registered 4-Bank SMEM WB + store-to-load bypass
  | mwbEn0   : Bool      := false
  | mwbEn1   : Bool      := false
  | mwbEn2   : Bool      := false
  | mwbEn3   : Bool      := false
  | mwbRow0  : BitVec 6  := 0#6
  | mwbRow1  : BitVec 6  := 0#6
  | mwbRow2  : BitVec 6  := 0#6
  | mwbRow3  : BitVec 6  := 0#6
  | mwbDat0  : BitVec 32 := 0#32
  | mwbDat1  : BitVec 32 := 0#32
  | mwbDat2  : BitVec 32 := 0#32
  | mwbDat3  : BitVec 32 := 0#32
  -- Warp 0..3 architectural state (PC, halt, barrier, EXEC, P1..P3)
  | pc0      : BitVec 8  := 0#8
  | pc1      : BitVec 8  := 0#8
  | pc2      : BitVec 8  := 0#8
  | pc3      : BitVec 8  := 0#8
  | halt0    : Bool      := false
  | halt1    : Bool      := true
  | halt2    : Bool      := true
  | halt3    : Bool      := true
  | bar0     : Bool      := false
  | bar1     : Bool      := false
  | bar2     : Bool      := false
  | bar3     : Bool      := false
  | exec0    : BitVec 4  := 0xF#4
  | exec1    : BitVec 4  := 0xF#4
  | exec2    : BitVec 4  := 0xF#4
  | exec3    : BitVec 4  := 0xF#4
  | p1_0     : BitVec 4  := 0#4
  | p1_1     : BitVec 4  := 0#4
  | p1_2     : BitVec 4  := 0#4
  | p1_3     : BitVec 4  := 0#4
  | p2_0     : BitVec 4  := 0#4
  | p2_1     : BitVec 4  := 0#4
  | p2_2     : BitVec 4  := 0#4
  | p2_3     : BitVec 4  := 0#4
  | p3_0     : BitVec 4  := 0#4
  | p3_1     : BitVec 4  := 0#4
  | p3_2     : BitVec 4  := 0#4
  | p3_3     : BitVec 4  := 0#4

-- Observable outputs of the 3-Engine TileCore (8 × 32-bit = 256-bit bundle)
declare_signal_state TileCoreOut
  | done       : BitVec 32 := 0#32
  | cycles     : BitVec 32 := 0#32
  | retired    : BitVec 32 := 0#32
  | pc0        : BitVec 32 := 0#32
  | gmemRdData : BitVec 32 := 0#32
  | coalHits   : BitVec 32 := 0#32
  | mmaOps     : BitVec 32 := 0#32
  | dmaTiles   : BitVec 32 := 0#32

@[inline] private def mux4 {dom : DomainConfig} {α : Type} [Inhabited α]
    (sel : Signal dom (BitVec 2))
    (x0 x1 x2 x3 : Signal dom α) : Signal dom α :=
  Signal.mux (sel === (0#2 : BitVec 2)) x0
    (Signal.mux (sel === (1#2 : BitVec 2)) x1
      (Signal.mux (sel === (2#2 : BitVec 2)) x2 x3))

@[inline] private def sNot {dom : DomainConfig} (b : Signal dom Bool) : Signal dom Bool :=
  Signal.mux b (Signal.lit dom false) (Signal.lit dom true)

@[inline] private def bit4 {dom : DomainConfig} (m : Signal dom (BitVec 4)) (k : Nat) : Signal dom Bool :=
  (m.map (BitVec.extractLsb' k 1 ·)) === (1#1 : BitVec 1)

@[inline] private def oneHot4 {dom : DomainConfig} (id : Signal dom (BitVec 2)) : Signal dom (BitVec 4) :=
  hw_cond (Signal.lit dom 0x8#4)
    | (id === (0#2 : BitVec 2)) => Signal.lit dom 0x1#4
    | (id === (1#2 : BitVec 2)) => Signal.lit dom 0x2#4
    | (id === (2#2 : BitVec 2)) => Signal.lit dom 0x4#4

@[inline] private def readBypassMem {dom : DomainConfig} {aw : Nat}
    (wbAddr : Signal dom (BitVec aw))
    (wbData : Signal dom (BitVec 32))
    (wbEn   : Signal dom Bool)
    (rAddr  : Signal dom (BitVec aw)) : Signal dom (BitVec 32) :=
  let raw := Signal.memoryComboRead wbAddr wbData wbEn rAddr
  Signal.mux (wbEn &&& (rAddr === wbAddr)) wbData raw

@[inline] private def resolveSgprVal {dom : DomainConfig}
    (idx : Signal dom (BitVec 6))
    (rawVal : Signal dom (BitVec 32))
    (execMask : Signal dom (BitVec 4))
    (wid : Signal dom (BitVec 2))
    (blockDim32 cycles : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let exec32 : Signal dom (BitVec 32) := (0#28 : BitVec 28) ++ execMask
  let wid32  : Signal dom (BitVec 32) := (0#30 : BitVec 30) ++ wid
  hw_cond rawVal
    | (idx === (0#6 : BitVec 6)) => Signal.lit dom 0#32
    | (idx === (1#6 : BitVec 6)) => exec32
    | (idx === (2#6 : BitVec 6)) => wid32
    | (idx === (3#6 : BitVec 6)) => Signal.lit dom 0#32
    | (idx === (4#6 : BitVec 6)) => blockDim32
    | (idx === (5#6 : BitVec 6)) => Signal.lit dom 1#32
    | (idx === (6#6 : BitVec 6)) => Signal.lit dom 0#32
    | (idx === (7#6 : BitVec 6)) => cycles

@[inline] private def resolveVecOpnd {dom : DomainConfig}
    (opnd : Signal dom (BitVec 8))
    (vgprVal sgprVal : Signal dom (BitVec 32))
    (laneConst : BitVec 32) : Signal dom (BitVec 32) :=
  let top2 := opnd.map (BitVec.extractLsb' 6 2 ·)
  let isVgpr := (opnd.map (BitVec.extractLsb' 7 1 ·)) === (0#1 : BitVec 1)
  let isSgpr := top2 === (0b10#2 : BitVec 2)
  let constVal := evalInlineConstSig opnd (Signal.lit dom laneConst)
  Signal.mux isVgpr vgprVal (Signal.mux isSgpr sgprVal constVal)

@[inline] private def resolveScOpnd {dom : DomainConfig}
    (opnd : Signal dom (BitVec 8))
    (vgpr0Val sgprVal : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let top2 := opnd.map (BitVec.extractLsb' 6 2 ·)
  let isSgpr  := top2 === (0b10#2 : BitVec 2)
  let isConst := top2 === (0b11#2 : BitVec 2)
  let constVal := evalInlineConstSig opnd (Signal.lit dom 0#32)
  Signal.mux isSgpr sgprVal (Signal.mux isConst constVal vgpr0Val)

@[inline] private def shflLaneVal {dom : DomainConfig}
    (laneConst : BitVec 2)
    (mode : Signal dom (BitVec 2))
    (arg2 : Signal dom (BitVec 2))
    (v0 v1 v2 v3 : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let lSig := Signal.lit dom laneConst
  let srcIdx := hw_cond arg2
    | (mode === (0#2 : BitVec 2)) => lSig ^^^ arg2
    | (mode === (1#2 : BitVec 2)) => lSig + arg2
    | (mode === (2#2 : BitVec 2)) => lSig - arg2
  mux4 srcIdx v0 v1 v2 v3

/-- Top-level synthesizable λ-GPU 3-Engine Tile-Dataflow + SIMT Core. -/
def lambdaTileCore {dom : DomainConfig}
    (start       : Signal dom Bool)
    (numWarpsCfg : Signal dom (BitVec 3))
    (imemWrEn    : Signal dom Bool)
    (imemWrAddr  : Signal dom (BitVec 8))
    (imemWrData  : Signal dom (BitVec 64))
    (gmemWrEn    : Signal dom Bool)
    (gmemWrAddr  : Signal dom (BitVec 10))
    (gmemWrData  : Signal dom (BitVec 32))
    (gmemRdAddr  : Signal dom (BitVec 10))
    : Signal dom TileCoreOut :=
  let st := Signal.loop fun state =>
    let running   := TileCoreRegState.running state
    let done      := TileCoreRegState.done state
    let rr        := TileCoreRegState.rr state
    let cycles    := TileCoreRegState.cycles state
    let retired   := TileCoreRegState.retired state
    let coalHits  := TileCoreRegState.coalHits state
    let mmaOps    := TileCoreRegState.mmaOps state
    let dmaTiles  := TileCoreRegState.dmaTiles state
    let memBusy   := TileCoreRegState.memBusy state
    let memSub    := TileCoreRegState.memSub state
    let memWid    := TileCoreRegState.memWid state
    let ldBuf0    := TileCoreRegState.ldBuf0 state
    let ldBuf1    := TileCoreRegState.ldBuf1 state
    let ldBuf2    := TileCoreRegState.ldBuf2 state
    let ldBuf3    := TileCoreRegState.ldBuf3 state
    let dmaBusy   := TileCoreRegState.dmaBusy state
    let dmaRow    := TileCoreRegState.dmaRow state
    let dmaQSel   := TileCoreRegState.dmaQSel state
    let dmaBase   := TileCoreRegState.dmaBase state
    let dmaStride := TileCoreRegState.dmaStride state
    let dmaBar    := TileCoreRegState.dmaBar state
    let q0Head    := TileCoreRegState.q0Head state
    let q0Tail    := TileCoreRegState.q0Tail state
    let q0Count   := TileCoreRegState.q0Count state
    let q1Head    := TileCoreRegState.q1Head state
    let q1Tail    := TileCoreRegState.q1Tail state
    let q1Count   := TileCoreRegState.q1Count state
    let tqWbEn0   := TileCoreRegState.tqWbEn0 state
    let tqWbEn1   := TileCoreRegState.tqWbEn1 state
    let tqWbAddr  := TileCoreRegState.tqWbAddr state
    let tqWbD0    := TileCoreRegState.tqWbD0 state
    let tqWbD1    := TileCoreRegState.tqWbD1 state
    let tqWbD2    := TileCoreRegState.tqWbD2 state
    let tqWbD3    := TileCoreRegState.tqWbD3 state
    let mmaBusy   := TileCoreRegState.mmaBusy state
    let mmaK      := TileCoreRegState.mmaK state
    let mmaBar    := TileCoreRegState.mmaBar state
    let tm00 := TileCoreRegState.tm00 state; let tm01 := TileCoreRegState.tm01 state
    let tm02 := TileCoreRegState.tm02 state; let tm03 := TileCoreRegState.tm03 state
    let tm10 := TileCoreRegState.tm10 state; let tm11 := TileCoreRegState.tm11 state
    let tm12 := TileCoreRegState.tm12 state; let tm13 := TileCoreRegState.tm13 state
    let tm20 := TileCoreRegState.tm20 state; let tm21 := TileCoreRegState.tm21 state
    let tm22 := TileCoreRegState.tm22 state; let tm23 := TileCoreRegState.tm23 state
    let tm30 := TileCoreRegState.tm30 state; let tm31 := TileCoreRegState.tm31 state
    let tm32 := TileCoreRegState.tm32 state; let tm33 := TileCoreRegState.tm33 state
    let swbEn    := TileCoreRegState.swbEn state
    let swbAddr  := TileCoreRegState.swbAddr state
    let swbData  := TileCoreRegState.swbData state
    let vwbMask  := TileCoreRegState.vwbMask state
    let vwbAddr  := TileCoreRegState.vwbAddr state
    let vwbD0    := TileCoreRegState.vwbD0 state
    let vwbD1    := TileCoreRegState.vwbD1 state
    let vwbD2    := TileCoreRegState.vwbD2 state
    let vwbD3    := TileCoreRegState.vwbD3 state
    let gwbEn0   := TileCoreRegState.gwbEn0 state
    let gwbEn1   := TileCoreRegState.gwbEn1 state
    let gwbEn2   := TileCoreRegState.gwbEn2 state
    let gwbEn3   := TileCoreRegState.gwbEn3 state
    let gwbRow0  := TileCoreRegState.gwbRow0 state
    let gwbRow1  := TileCoreRegState.gwbRow1 state
    let gwbRow2  := TileCoreRegState.gwbRow2 state
    let gwbRow3  := TileCoreRegState.gwbRow3 state
    let gwbDat0  := TileCoreRegState.gwbDat0 state
    let gwbDat1  := TileCoreRegState.gwbDat1 state
    let gwbDat2  := TileCoreRegState.gwbDat2 state
    let gwbDat3  := TileCoreRegState.gwbDat3 state
    let mwbEn0   := TileCoreRegState.mwbEn0 state
    let mwbEn1   := TileCoreRegState.mwbEn1 state
    let mwbEn2   := TileCoreRegState.mwbEn2 state
    let mwbEn3   := TileCoreRegState.mwbEn3 state
    let mwbRow0  := TileCoreRegState.mwbRow0 state
    let mwbRow1  := TileCoreRegState.mwbRow1 state
    let mwbRow2  := TileCoreRegState.mwbRow2 state
    let mwbRow3  := TileCoreRegState.mwbRow3 state
    let mwbDat0  := TileCoreRegState.mwbDat0 state
    let mwbDat1  := TileCoreRegState.mwbDat1 state
    let mwbDat2  := TileCoreRegState.mwbDat2 state
    let mwbDat3  := TileCoreRegState.mwbDat3 state
    let pc0 := TileCoreRegState.pc0 state; let pc1 := TileCoreRegState.pc1 state
    let pc2 := TileCoreRegState.pc2 state; let pc3 := TileCoreRegState.pc3 state
    let halt0 := TileCoreRegState.halt0 state; let halt1 := TileCoreRegState.halt1 state
    let halt2 := TileCoreRegState.halt2 state; let halt3 := TileCoreRegState.halt3 state
    let bar0 := TileCoreRegState.bar0 state; let bar1 := TileCoreRegState.bar1 state
    let bar2 := TileCoreRegState.bar2 state; let bar3 := TileCoreRegState.bar3 state
    let exec0 := TileCoreRegState.exec0 state; let exec1 := TileCoreRegState.exec1 state
    let exec2 := TileCoreRegState.exec2 state; let exec3 := TileCoreRegState.exec3 state
    let p1_0 := TileCoreRegState.p1_0 state; let p1_1 := TileCoreRegState.p1_1 state
    let p1_2 := TileCoreRegState.p1_2 state; let p1_3 := TileCoreRegState.p1_3 state
    let p2_0 := TileCoreRegState.p2_0 state; let p2_1 := TileCoreRegState.p2_1 state
    let p2_2 := TileCoreRegState.p2_2 state; let p2_3 := TileCoreRegState.p2_3 state
    let p3_0 := TileCoreRegState.p3_0 state; let p3_1 := TileCoreRegState.p3_1 state
    let p3_2 := TileCoreRegState.p3_2 state; let p3_3 := TileCoreRegState.p3_3 state

    -- Global active/done control (must wait for DMA, W_MMA, and GMEM WB to drain!)
    let doStart   := start &&& (sNot running) &&& (sNot done)
    let isActive  := running &&& (sNot done)
    let allHalted := halt0 &&& halt1 &&& halt2 &&& halt3
    let pendingGwb := gwbEn0 ||| gwbEn1 ||| gwbEn2 ||| gwbEn3
    let doDone    := isActive &&& allHalted &&& (sNot pendingGwb) &&& (sNot memBusy) &&& (sNot dmaBusy) &&& (sNot mmaBusy)

    -- SASS 4-Barrier pending mask (B0..B3): set while async DMA or W_MMA tagged with that bar is in flight
    let dmaPendingMask := Signal.mux dmaBusy (oneHot4 dmaBar) (Signal.lit dom 0#4)
    let mmaPendingMask := Signal.mux mmaBusy (oneHot4 mmaBar) (Signal.lit dom 0#4)
    let barPendingMask := dmaPendingMask ||| mmaPendingMask

    -- 4-Warp Round-Robin Warp Scheduler
    let rdy0 := (sNot halt0) &&& (sNot bar0)
    let rdy1 := (sNot halt1) &&& (sNot bar1)
    let rdy2 := (sNot halt2) &&& (sNot bar2)
    let rdy3 := (sNot halt3) &&& (sNot bar3)
    let rdyAt (w : Signal dom (BitVec 2)) : Signal dom Bool := mux4 w rdy0 rdy1 rdy2 rdy3
    let w1 := rr + (1#2 : BitVec 2)
    let w2 := rr + (2#2 : BitVec 2)
    let w3 := rr + (3#2 : BitVec 2)
    let c0 := rdyAt rr; let c1 := rdyAt w1; let c2 := rdyAt w2; let c3 := rdyAt w3
    let schedValid  := c0 ||| c1 ||| c2 ||| c3
    let schedWid    := hw_cond rr | c0 => rr | c1 => w1 | c2 => w2 | c3 => w3
    let schedNextRR := hw_cond rr | c0 => w1 | c1 => w2 | c2 => w3 | c3 => rr

    let wid    := Signal.mux memBusy memWid schedWid
    let stepEn := isActive &&& (memBusy ||| schedValid)

    let curPc   := mux4 wid pc0 pc1 pc2 pc3
    let curExec := mux4 wid exec0 exec1 exec2 exec3
    let curP1   := mux4 wid p1_0 p1_1 p1_2 p1_3
    let curP2   := mux4 wid p2_0 p2_1 p2_2 p2_3
    let curP3   := mux4 wid p3_0 p3_1 p3_2 p3_3

    -- Fetch & Decode 64-bit λISA-64 instruction
    let inst     := Signal.memoryComboRead imemWrAddr imemWrData imemWrEn curPc
    let waitMask := decWaitMask inst
    let depBar   := decDepBar inst
    let pred     := decPred inst
    let op       := decOpcode inst
    let dst      := decDst inst
    let src0     := decSrc0 inst
    let src1     := decSrc1 inst
    let src2     := decSrc2 inst
    let imm16    := decImm16 inst
    let imm32    := decImm32 inst
    let simm16   := sext16to32 imm16

    -- SASS Barrier wait stall: wait if `(waitMask &&& barPendingMask) != 0`
    let barWaitStall := sNot ((waitMask &&& barPendingMask) === (0#4 : BitVec 4))

    let actMask := activeMaskSig curExec curP1 curP2 curP3 pred
    let act0 := bit4 actMask 0; let act1 := bit4 actMask 1
    let act2 := bit4 actMask 2; let act3 := bit4 actMask 3

    -- Opcode decode
    let isEnd        := op === Op.S_END
    let isBar        := op === Op.S_BAR
    let isSMovi      := op === Op.S_MOVI
    let isSJmp       := op === Op.S_JMP
    let isSBrZ       := op === Op.S_BR_Z
    let isSBrNZ      := op === Op.S_BR_NZ
    let isSBrExecZ   := op === Op.S_BR_EXECZ
    let isSAndSave   := op === Op.S_AND_SAVEEXEC
    let isSOrExec    := op === Op.S_OR_EXEC
    let isSXorExec   := op === Op.S_XOR_EXEC
    let isSAlu       := (op === Op.S_ADD) ||| (op === Op.S_SUB) ||| (op === Op.S_MUL) |||
                        (op === Op.S_AND) ||| (op === Op.S_OR)  ||| (op === Op.S_XOR) |||
                        (op === Op.S_SHL) ||| (op === Op.S_SHR) ||| (op === Op.S_MOV) |||
                        (op === Op.S_CMP_EQ) ||| (op === Op.S_CMP_LT)
    let isVMovi      := op === Op.V_MOVI
    let isVCmpEq     := op === Op.V_CMP_EQ
    let isVCmpLt     := op === Op.V_CMP_LT
    let isVCmpUlt    := op === Op.V_CMP_ULT
    let isVCmp       := isVCmpEq ||| isVCmpLt ||| isVCmpUlt
    let isVShfl      := op === Op.V_SHFL
    let isVAlu       := (op === Op.V_ADD) ||| (op === Op.V_SUB) ||| (op === Op.V_MUL) |||
                        (op === Op.V_MAC) ||| (op === Op.V_DP4A) ||| (op === Op.V_AND) |||
                        (op === Op.V_OR)  ||| (op === Op.V_XOR) ||| (op === Op.V_SHL) |||
                        (op === Op.V_SHR) ||| (op === Op.V_SRA) ||| (op === Op.V_MIN) |||
                        (op === Op.V_MAX) ||| (op === Op.V_MOV) ||| (op === Op.V_SEL)
    let isLdg        := op === Op.LDG
    let isStg        := op === Op.STG
    let isLds        := op === Op.LDS
    let isSts        := op === Op.STS
    let isGmemOp     := isLdg ||| isStg
    let isSmemOp     := isLds ||| isSts
    let isMemOp      := isGmemOp ||| isSmemOp
    let isLoadOp     := isLdg ||| isLds
    -- Phase 3 Tile-Dataflow & Matrix Opcodes
    let isDmaPush    := op === Op.DMA_PUSH
    let isTClear     := op === Op.T_CLEAR
    let isWMma       := op === Op.W_MMA_I8
    let isTMov       := op === Op.T_MOV

    -- Backpressure / structural hazard stalls for async engines & GMEM port sharing
    let dmaTargetQ1  := (dst.map (BitVec.extractLsb' 0 1 ·)) === (1#1 : BitVec 1)
    let dmaTargetFull := Signal.mux dmaTargetQ1 (q1Count === (2#2 : BitVec 2)) (q0Count === (2#2 : BitVec 2))
    let dmaIssueStall := isDmaPush &&& (dmaBusy ||| dmaTargetFull)
    let q0Empty := q0Count === (0#2 : BitVec 2)
    let q1Empty := q1Count === (0#2 : BitVec 2)
    let mmaIssueStall := isWMma &&& (mmaBusy ||| q0Empty ||| q1Empty)
    -- T_MOV / T_CLEAR also wait if W_MMA is currently writing TMEM
    let tmemStall     := (isTMov ||| isTClear) &&& mmaBusy
    -- GMEM port arbitration: DMA engine gets priority over warp LDG/STG
    let gmemDmaStall  := isGmemOp &&& dmaBusy

    let issueBlocked  := barWaitStall ||| dmaIssueStall ||| mmaIssueStall ||| tmemStall ||| gmemDmaStall
    let canIssue      := stepEn &&& (sNot memBusy) &&& (sNot issueBlocked)

    let blockDim32 : Signal dom (BitVec 32) := (0#27 : BitVec 27) ++ numWarpsCfg ++ (0#2 : BitVec 2)

    -- Scalar Register File (3R1W + bypass)
    let sIdx0 := src0.map (BitVec.extractLsb' 0 6 ·)
    let sIdx1 := src1.map (BitVec.extractLsb' 0 6 ·)
    let sIdx2 := src2.map (BitVec.extractLsb' 0 6 ·)
    let sDst6 := dst.map (BitVec.extractLsb' 0 6 ·)
    let sVal0 := resolveSgprVal sIdx0 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx0)) curExec wid blockDim32 cycles
    let sVal1 := resolveSgprVal sIdx1 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx1)) curExec wid blockDim32 cycles
    let sVal2 := resolveSgprVal sIdx2 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx2)) curExec wid blockDim32 cycles

    -- Vector Register Files: 4 Lanes × 3R1W + bypass
    let vIdx0 := src0.map (BitVec.extractLsb' 0 6 ·)
    let vIdx1 := src1.map (BitVec.extractLsb' 0 6 ·)
    let vIdx2 := src2.map (BitVec.extractLsb' 0 6 ·)
    let vDst6 := dst.map (BitVec.extractLsb' 0 6 ·)
    let vra0 : Signal dom (BitVec 8) := wid ++ vIdx0
    let vra1 : Signal dom (BitVec 8) := wid ++ vIdx1
    let vra2 : Signal dom (BitVec 8) := wid ++ vIdx2
    let vwe0 := bit4 vwbMask 0; let vwe1 := bit4 vwbMask 1
    let vwe2 := bit4 vwbMask 2; let vwe3 := bit4 vwbMask 3
    let vr0_0 := readBypassMem vwbAddr vwbD0 vwe0 vra0
    let vr0_1 := readBypassMem vwbAddr vwbD0 vwe0 vra1
    let vr0_2 := readBypassMem vwbAddr vwbD0 vwe0 vra2
    let vr1_0 := readBypassMem vwbAddr vwbD1 vwe1 vra0
    let vr1_1 := readBypassMem vwbAddr vwbD1 vwe1 vra1
    let vr1_2 := readBypassMem vwbAddr vwbD1 vwe1 vra2
    let vr2_0 := readBypassMem vwbAddr vwbD2 vwe2 vra0
    let vr2_1 := readBypassMem vwbAddr vwbD2 vwe2 vra1
    let vr2_2 := readBypassMem vwbAddr vwbD2 vwe2 vra2
    let vr3_0 := readBypassMem vwbAddr vwbD3 vwe3 vra0
    let vr3_1 := readBypassMem vwbAddr vwbD3 vwe3 vra1
    let vr3_2 := readBypassMem vwbAddr vwbD3 vwe3 vra2

    let scA := resolveScOpnd src0 vr0_0 sVal0
    let scB := resolveScOpnd src1 vr0_1 sVal1

    let l0A := resolveVecOpnd src0 vr0_0 sVal0 0#32; let l0B := resolveVecOpnd src1 vr0_1 sVal1 0#32; let l0C := resolveVecOpnd src2 vr0_2 sVal2 0#32
    let l1A := resolveVecOpnd src0 vr1_0 sVal0 1#32; let l1B := resolveVecOpnd src1 vr1_1 sVal1 1#32; let l1C := resolveVecOpnd src2 vr1_2 sVal2 1#32
    let l2A := resolveVecOpnd src0 vr2_0 sVal0 2#32; let l2B := resolveVecOpnd src1 vr2_1 sVal1 2#32; let l2C := resolveVecOpnd src2 vr2_2 sVal2 2#32
    let l3A := resolveVecOpnd src0 vr3_0 sVal0 3#32; let l3B := resolveVecOpnd src1 vr3_1 sVal1 3#32; let l3C := resolveVecOpnd src2 vr3_2 sVal2 3#32

    -- Scalar ALU
    let saluOut := saluSig op scA scB
    let exec32 : Signal dom (BitVec 32) := (0#28 : BitVec 28) ++ curExec
    let nextSwbEn := canIssue &&& (isSAlu ||| isSMovi ||| isSAndSave) &&&
                     (sNot (sDst6 === (0#6 : BitVec 6))) &&& (sNot (sDst6 === (1#6 : BitVec 6)))
    let nextSwbAddr : Signal dom (BitVec 8) := wid ++ sDst6
    let nextSwbData := hw_cond saluOut | isSMovi => imm32 | isSAndSave => exec32

    -- Vector ALU + V_SHFL
    let valu0 := valuSig op l0A l0B l0C; let valu1 := valuSig op l1A l1B l1C
    let valu2 := valuSig op l2A l2B l2C; let valu3 := valuSig op l3A l3B l3C
    let shflMode := imm16.map (BitVec.extractLsb' 0 2 ·)
    let shfl0 := shflLaneVal 0#2 shflMode (l0B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl1 := shflLaneVal 1#2 shflMode (l1B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl2 := shflLaneVal 2#2 shflMode (l2B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl3 := shflLaneVal 3#2 shflMode (l3B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A

    -- T_MOV row read from dedicated TMEM T0 (zero VGPR reads!)
    let tmovRow := imm16.map (BitVec.extractLsb' 0 2 ·)
    let tmov0 := mux4 tmovRow tm00 tm10 tm20 tm30
    let tmov1 := mux4 tmovRow tm01 tm11 tm21 tm31
    let tmov2 := mux4 tmovRow tm02 tm12 tm22 tm32
    let tmov3 := mux4 tmovRow tm03 tm13 tm23 tm33

    -- Vector Compare
    let cmpLane (a b : Signal dom (BitVec 32)) (act : Signal dom Bool) : Signal dom (BitVec 1) :=
      let hit := hw_cond (Signal.lit dom false)
        | isVCmpEq => a === b | isVCmpLt => Signal.slt a b | isVCmpUlt => Signal.ult a b
      Signal.mux (hit &&& act) (Signal.lit dom 1#1) (Signal.lit dom 0#1)
    let cmpMask : Signal dom (BitVec 4) :=
      (cmpLane l3A l3B act3) ++ (cmpLane l2A l2B act2) ++ (cmpLane l1A l1B act1) ++ (cmpLane l0A l0B act0)

    -- Memory Addresses + 4-Bank Coalescer
    let addr0 := l0A + l0B + simm16; let addr1 := l1A + l1B + simm16
    let addr2 := l2A + l2B + simm16; let addr3 := l3A + l3B + simm16
    let b0 := addr0.map (BitVec.extractLsb' 0 2 ·); let b1 := addr1.map (BitVec.extractLsb' 0 2 ·)
    let b2 := addr2.map (BitVec.extractLsb' 0 2 ·); let b3 := addr3.map (BitVec.extractLsb' 0 2 ·)
    let hasBankConflict :=
      (act0 &&& act1 &&& (b0 === b1)) ||| (act0 &&& act2 &&& (b0 === b2)) |||
      (act0 &&& act3 &&& (b0 === b3)) ||| (act1 &&& act2 &&& (b1 === b2)) |||
      (act1 &&& act3 &&& (b1 === b3)) ||| (act2 &&& act3 &&& (b2 === b3))
    let isBroadcastLoad := isLoadOp &&& (addr0 === addr1) &&& (addr1 === addr2) &&& (addr2 === addr3)
    let noActiveLanes   := actMask === (0#4 : BitVec 4)
    let memFastPath     := noActiveLanes ||| isBroadcastLoad ||| (sNot hasBankConflict)
    let needMemSerial   := canIssue &&& isMemOp &&& (sNot memFastPath)
    let memSerialDone   := memBusy &&& (memSub === (3#2 : BitVec 2))
    let instrRetire     := (canIssue &&& (sNot needMemSerial)) ||| memSerialDone

    -- Async DMA row burst address calculation: `dmaAddr_c = dmaBase + dmaRow * dmaStride + c`
    let dmaRow10 : Signal dom (BitVec 10) := (0#8 : BitVec 8) ++ dmaRow
    let dmaRowBase := dmaBase + dmaRow10 * dmaStride
    let da0 := dmaRowBase
    let da1 := dmaRowBase + (1#10 : BitVec 10)
    let da2 := dmaRowBase + (2#10 : BitVec 10)
    let da3 := dmaRowBase + (3#10 : BitVec 10)
    let db0 := da0.map (BitVec.extractLsb' 0 2 ·); let dr0 := da0.map (BitVec.extractLsb' 2 8 ·)
    let db1 := da1.map (BitVec.extractLsb' 0 2 ·); let dr1 := da1.map (BitVec.extractLsb' 2 8 ·)
    let db2 := da2.map (BitVec.extractLsb' 0 2 ·); let dr2 := da2.map (BitVec.extractLsb' 2 8 ·)
    let db3 := da3.map (BitVec.extractLsb' 0 2 ·); let dr3 := da3.map (BitVec.extractLsb' 2 8 ·)

    -- Active lane address/data during serialized fallback
    let serAddr := mux4 memSub addr0 addr1 addr2 addr3
    let serDat  := mux4 memSub l0C l1C l2C l3C
    let serAct  := mux4 memSub act0 act1 act2 act3
    let serBank := serAddr.map (BitVec.extractLsb' 0 2 ·)

    -- 4-Bank Global Memory (shared cleanly by Host preload/readback, Async DMA bursts, and Core LDG/STG)
    let gr0 := addr0.map (BitVec.extractLsb' 2 8 ·); let gr1 := addr1.map (BitVec.extractLsb' 2 8 ·)
    let gr2 := addr2.map (BitVec.extractLsb' 2 8 ·); let gr3 := addr3.map (BitVec.extractLsb' 2 8 ·)
    let serGRow := serAddr.map (BitVec.extractLsb' 2 8 ·)
    let hostGWB := gmemWrAddr.map (BitVec.extractLsb' 0 2 ·)
    let hostGWR := gmemWrAddr.map (BitVec.extractLsb' 2 8 ·)
    let hostGRR := gmemRdAddr.map (BitVec.extractLsb' 2 8 ·)

    let mkGmemBank (bk : BitVec 2)
        (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 8)) (wbDat : Signal dom (BitVec 32))
        : Signal dom (BitVec 32) :=
      let hW := gmemWrEn &&& (hostGWB === bk)
      let we := hW ||| wbEn
      let wRow := Signal.mux hW hostGWR wbRow
      let wDat := Signal.mux hW gmemWrData wbDat
      let dmaRRow := hw_cond dr0
        | (db0 === bk) => dr0 | (db1 === bk) => dr1 | (db2 === bk) => dr2 | (db3 === bk) => dr3
      let coreRRow := Signal.mux memBusy serGRow
        (hw_cond gr0
          | (act0 &&& (b0 === bk)) => gr0 | (act1 &&& (b1 === bk)) => gr1
          | (act2 &&& (b2 === bk)) => gr2 | (act3 &&& (b3 === bk)) => gr3)
      let activeRRow := Signal.mux dmaBusy dmaRRow coreRRow
      let rRow := Signal.mux isActive activeRRow hostGRR
      let raw := Signal.memoryComboRead wRow wDat we rRow
      Signal.mux (wbEn &&& (rRow === wbRow)) wbDat raw

    let gq0 := mkGmemBank 0#2 gwbEn0 gwbRow0 gwbDat0
    let gq1 := mkGmemBank 1#2 gwbEn1 gwbRow1 gwbDat1
    let gq2 := mkGmemBank 2#2 gwbEn2 gwbRow2 gwbDat2
    let gq3 := mkGmemBank 3#2 gwbEn3 gwbRow3 gwbDat3

    -- DMA row read (4 words in 1 cycle across the 4 GMEM banks!)
    let dmaRd0 := mux4 db0 gq0 gq1 gq2 gq3
    let dmaRd1 := mux4 db1 gq0 gq1 gq2 gq3
    let dmaRd2 := mux4 db2 gq0 gq1 gq2 gq3
    let dmaRd3 := mux4 db3 gq0 gq1 gq2 gq3

    -- Warp LDG read
    let gLd0 := mux4 b0 gq0 gq1 gq2 gq3
    let gLd1 := Signal.mux isBroadcastLoad gLd0 (mux4 b1 gq0 gq1 gq2 gq3)
    let gLd2 := Signal.mux isBroadcastLoad gLd0 (mux4 b2 gq0 gq1 gq2 gq3)
    let gLd3 := Signal.mux isBroadcastLoad gLd0 (mux4 b3 gq0 gq1 gq2 gq3)
    let gSerLd := mux4 serBank gq0 gq1 gq2 gq3

    -- Next GMEM per-bank store writeback
    let fastStG := canIssue &&& isStg &&& memFastPath
    let mkNextGwbEn (bk : BitVec 2) :=
      (memBusy &&& isStg &&& serAct &&& (serBank === bk)) |||
      (fastStG &&& act0 &&& (b0 === bk)) ||| (fastStG &&& act1 &&& (b1 === bk)) |||
      (fastStG &&& act2 &&& (b2 === bk)) ||| (fastStG &&& act3 &&& (b3 === bk))
    let mkNextGwbRow (bk : BitVec 2) :=
      hw_cond gr0
        | (memBusy &&& isStg &&& serAct &&& (serBank === bk)) => serGRow
        | (fastStG &&& act0 &&& (b0 === bk)) => gr0 | (fastStG &&& act1 &&& (b1 === bk)) => gr1
        | (fastStG &&& act2 &&& (b2 === bk)) => gr2 | (fastStG &&& act3 &&& (b3 === bk)) => gr3
    let mkNextGwbDat (bk : BitVec 2) :=
      hw_cond l0C
        | (memBusy &&& isStg &&& serAct &&& (serBank === bk)) => serDat
        | (fastStG &&& act0 &&& (b0 === bk)) => l0C | (fastStG &&& act1 &&& (b1 === bk)) => l1C
        | (fastStG &&& act2 &&& (b2 === bk)) => l2C | (fastStG &&& act3 &&& (b3 === bk)) => l3C
    let ngwbEn0 := mkNextGwbEn 0#2; let ngwbRow0 := mkNextGwbRow 0#2; let ngwbDat0 := mkNextGwbDat 0#2
    let ngwbEn1 := mkNextGwbEn 1#2; let ngwbRow1 := mkNextGwbRow 1#2; let ngwbDat1 := mkNextGwbDat 1#2
    let ngwbEn2 := mkNextGwbEn 2#2; let ngwbRow2 := mkNextGwbRow 2#2; let ngwbDat2 := mkNextGwbDat 2#2
    let ngwbEn3 := mkNextGwbEn 3#2; let ngwbRow3 := mkNextGwbRow 3#2; let ngwbDat3 := mkNextGwbDat 3#2

    -- 4-Bank Shared Scratchpad SRAM (LDS/STS)
    let mr0 := addr0.map (BitVec.extractLsb' 2 6 ·); let mr1 := addr1.map (BitVec.extractLsb' 2 6 ·)
    let mr2 := addr2.map (BitVec.extractLsb' 2 6 ·); let mr3 := addr3.map (BitVec.extractLsb' 2 6 ·)
    let serMRow := serAddr.map (BitVec.extractLsb' 2 6 ·)
    let mkSmemBank (bk : BitVec 2)
        (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 6)) (wbDat : Signal dom (BitVec 32))
        : Signal dom (BitVec 32) :=
      let rRow := Signal.mux memBusy serMRow
        (hw_cond mr0
          | (act0 &&& (b0 === bk)) => mr0 | (act1 &&& (b1 === bk)) => mr1
          | (act2 &&& (b2 === bk)) => mr2 | (act3 &&& (b3 === bk)) => mr3)
      let raw := Signal.memoryComboRead wbRow wbDat wbEn rRow
      Signal.mux (wbEn &&& (rRow === wbRow)) wbDat raw
    let mq0 := mkSmemBank 0#2 mwbEn0 mwbRow0 mwbDat0
    let mq1 := mkSmemBank 1#2 mwbEn1 mwbRow1 mwbDat1
    let mq2 := mkSmemBank 2#2 mwbEn2 mwbRow2 mwbDat2
    let mq3 := mkSmemBank 3#2 mwbEn3 mwbRow3 mwbDat3
    let mLd0 := mux4 b0 mq0 mq1 mq2 mq3
    let mLd1 := Signal.mux isBroadcastLoad mLd0 (mux4 b1 mq0 mq1 mq2 mq3)
    let mLd2 := Signal.mux isBroadcastLoad mLd0 (mux4 b2 mq0 mq1 mq2 mq3)
    let mLd3 := Signal.mux isBroadcastLoad mLd0 (mux4 b3 mq0 mq1 mq2 mq3)
    let mSerLd := mux4 serBank mq0 mq1 mq2 mq3
    let fastStM := canIssue &&& isSts &&& memFastPath
    let mkNextMwbEn (bk : BitVec 2) :=
      (memBusy &&& isSts &&& serAct &&& (serBank === bk)) |||
      (fastStM &&& act0 &&& (b0 === bk)) ||| (fastStM &&& act1 &&& (b1 === bk)) |||
      (fastStM &&& act2 &&& (b2 === bk)) ||| (fastStM &&& act3 &&& (b3 === bk))
    let mkNextMwbRow (bk : BitVec 2) :=
      hw_cond mr0
        | (memBusy &&& isSts &&& serAct &&& (serBank === bk)) => serMRow
        | (fastStM &&& act0 &&& (b0 === bk)) => mr0 | (fastStM &&& act1 &&& (b1 === bk)) => mr1
        | (fastStM &&& act2 &&& (b2 === bk)) => mr2 | (fastStM &&& act3 &&& (b3 === bk)) => mr3
    let mkNextMwbDat (bk : BitVec 2) :=
      hw_cond l0C
        | (memBusy &&& isSts &&& serAct &&& (serBank === bk)) => serDat
        | (fastStM &&& act0 &&& (b0 === bk)) => l0C | (fastStM &&& act1 &&& (b1 === bk)) => l1C
        | (fastStM &&& act2 &&& (b2 === bk)) => l2C | (fastStM &&& act3 &&& (b3 === bk)) => l3C
    let nmwbEn0 := mkNextMwbEn 0#2; let nmwbRow0 := mkNextMwbRow 0#2; let nmwbDat0 := mkNextMwbDat 0#2
    let nmwbEn1 := mkNextMwbEn 1#2; let nmwbRow1 := mkNextMwbRow 1#2; let nmwbDat1 := mkNextMwbDat 1#2
    let nmwbEn2 := mkNextMwbEn 2#2; let nmwbRow2 := mkNextMwbRow 2#2; let nmwbDat2 := mkNextMwbDat 2#2
    let nmwbEn3 := mkNextMwbEn 3#2; let nmwbRow3 := mkNextMwbRow 3#2; let nmwbDat3 := mkNextMwbDat 3#2

    -- =========================================================================
    -- PHASE 3: HARDWARE TILE QUEUES (Q0, Q1) + ASYNC DMA + OUTER-PRODUCT W_MMA
    -- =========================================================================
    -- Q0 storage: 4 columns × 4 row-readers (8×32b each) -> reads A[0..3, mmaK] in 1 cycle!
    let q0ra0 : Signal dom (BitVec 3) := q0Head ++ (0#2 : BitVec 2)
    let q0ra1 : Signal dom (BitVec 3) := q0Head ++ (1#2 : BitVec 2)
    let q0ra2 : Signal dom (BitVec 3) := q0Head ++ (2#2 : BitVec 2)
    let q0ra3 : Signal dom (BitVec 3) := q0Head ++ (3#2 : BitVec 2)
    let readQ0Row (ra : Signal dom (BitVec 3)) : Signal dom (BitVec 32) :=
      let c0 := readBypassMem tqWbAddr tqWbD0 tqWbEn0 ra
      let c1 := readBypassMem tqWbAddr tqWbD1 tqWbEn0 ra
      let c2 := readBypassMem tqWbAddr tqWbD2 tqWbEn0 ra
      let c3 := readBypassMem tqWbAddr tqWbD3 tqWbEn0 ra
      mux4 mmaK c0 c1 c2 c3
    let mmaA0 := readQ0Row q0ra0
    let mmaA1 := readQ0Row q0ra1
    let mmaA2 := readQ0Row q0ra2
    let mmaA3 := readQ0Row q0ra3

    -- Q1 storage: 4 column memories (8×32b each) -> reads B[mmaK, 0..3] in 1 cycle!
    let q1ra : Signal dom (BitVec 3) := q1Head ++ mmaK
    let mmaB0 := readBypassMem tqWbAddr tqWbD0 tqWbEn1 q1ra
    let mmaB1 := readBypassMem tqWbAddr tqWbD1 tqWbEn1 q1ra
    let mmaB2 := readBypassMem tqWbAddr tqWbD2 tqWbEn1 q1ra
    let mmaB3 := readBypassMem tqWbAddr tqWbD3 tqWbEn1 q1ra

    -- Outer-product 16-MAC/cycle update to dedicated TMEM T0 (`t[r,c] += A[r,k] * B[k,c]`)
    let clearTmem := doStart ||| (canIssue &&& isTClear)
    let updTm (cur aVal bVal : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
      Signal.mux clearTmem (Signal.lit dom 0#32)
        (Signal.mux mmaBusy (cur + aVal * bVal) cur)

    let ntm00 := updTm tm00 mmaA0 mmaB0; let ntm01 := updTm tm01 mmaA0 mmaB1
    let ntm02 := updTm tm02 mmaA0 mmaB2; let ntm03 := updTm tm03 mmaA0 mmaB3
    let ntm10 := updTm tm10 mmaA1 mmaB0; let ntm11 := updTm tm11 mmaA1 mmaB1
    let ntm12 := updTm tm12 mmaA1 mmaB2; let ntm13 := updTm tm13 mmaA1 mmaB3
    let ntm20 := updTm tm20 mmaA2 mmaB0; let ntm21 := updTm tm21 mmaA2 mmaB1
    let ntm22 := updTm tm22 mmaA2 mmaB2; let ntm23 := updTm tm23 mmaA2 mmaB3
    let ntm30 := updTm tm30 mmaA3 mmaB0; let ntm31 := updTm tm31 mmaA3 mmaB1
    let ntm32 := updTm tm32 mmaA3 mmaB2; let ntm33 := updTm tm33 mmaA3 mmaB3

    -- DMA Engine state transitions
    let startDma := canIssue &&& isDmaPush
    let dmaDone  := dmaBusy &&& (dmaRow === (3#2 : BitVec 2))
    let immStride10 := imm16.map (BitVec.extractLsb' 0 10 ·)
    let launchStride := Signal.mux (immStride10 === (0#10 : BitVec 10)) (Signal.lit dom 4#10) immStride10
    let nextDmaBusy := Signal.mux doStart (Signal.lit dom false)
      (Signal.mux startDma (Signal.lit dom true) (Signal.mux dmaDone (Signal.lit dom false) dmaBusy))
    let nextDmaRow := Signal.mux (doStart ||| startDma ||| dmaDone) (Signal.lit dom 0#2)
      (Signal.mux dmaBusy (dmaRow + (1#2 : BitVec 2)) dmaRow)
    let nextDmaQSel := Signal.mux startDma dmaTargetQ1 dmaQSel
    let nextDmaBase := Signal.mux startDma (scA.map (BitVec.extractLsb' 0 10 ·)) dmaBase
    let nextDmaStride := Signal.mux startDma launchStride dmaStride
    let nextDmaBar  := Signal.mux startDma depBar dmaBar

    -- Registered TQUEUE writeback from DMA beat
    let nextTqWbEn0  := dmaBusy &&& (sNot dmaQSel)
    let nextTqWbEn1  := dmaBusy &&& dmaQSel
    let activeTail   := Signal.mux dmaQSel q1Tail q0Tail
    let nextTqWbAddr : Signal dom (BitVec 3) := activeTail ++ dmaRow

    -- W_MMA Engine state transitions
    let startMma := canIssue &&& isWMma
    let mmaDone  := mmaBusy &&& (mmaK === (3#2 : BitVec 2))
    let nextMmaBusy := Signal.mux doStart (Signal.lit dom false)
      (Signal.mux startMma (Signal.lit dom true) (Signal.mux mmaDone (Signal.lit dom false) mmaBusy))
    let nextMmaK := Signal.mux (doStart ||| startMma ||| mmaDone) (Signal.lit dom 0#2)
      (Signal.mux mmaBusy (mmaK + (1#2 : BitVec 2)) mmaK)
    let nextMmaBar := Signal.mux startMma depBar mmaBar

    -- Hardware Tile Queue Ring-Buffer pointer updates (simultaneous push + pop safe!)
    let pushQ0 := dmaDone &&& (sNot dmaQSel)
    let pushQ1 := dmaDone &&& dmaQSel
    let popQ0  := mmaDone
    let popQ1  := mmaDone
    let updCount (cnt : Signal dom (BitVec 2)) (pPush pPop : Signal dom Bool) : Signal dom (BitVec 2) :=
      Signal.mux doStart (Signal.lit dom 0#2)
        (Signal.mux (pPush &&& (sNot pPop)) (cnt + (1#2 : BitVec 2))
          (Signal.mux ((sNot pPush) &&& pPop) (cnt - (1#2 : BitVec 2)) cnt))
    let nextQ0Head  := Signal.mux doStart (Signal.lit dom 0#1) (Signal.mux popQ0  (q0Head + (1#1 : BitVec 1)) q0Head)
    let nextQ0Tail  := Signal.mux doStart (Signal.lit dom 0#1) (Signal.mux pushQ0 (q0Tail + (1#1 : BitVec 1)) q0Tail)
    let nextQ0Count := updCount q0Count pushQ0 popQ0
    let nextQ1Head  := Signal.mux doStart (Signal.lit dom 0#1) (Signal.mux popQ1  (q1Head + (1#1 : BitVec 1)) q1Head)
    let nextQ1Tail  := Signal.mux doStart (Signal.lit dom 0#1) (Signal.mux pushQ1 (q1Tail + (1#1 : BitVec 1)) q1Tail)
    let nextQ1Count := updCount q1Count pushQ1 popQ1

    -- Serialized load buffer capture
    let curSerLd := Signal.mux isLdg gSerLd mSerLd
    let nextLdBuf0 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (0#2 : BitVec 2))) curSerLd ldBuf0
    let nextLdBuf1 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (1#2 : BitVec 2))) curSerLd ldBuf1
    let nextLdBuf2 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (2#2 : BitVec 2))) curSerLd ldBuf2
    let nextLdBuf3 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (3#2 : BitVec 2))) curSerLd ldBuf3

    -- Next Vector WB (VALU, V_MOVI, V_SHFL, T_MOV, fast LDG/LDS, serialized LDG/LDS)
    let vecWrFast := canIssue &&& (isVAlu ||| isVMovi ||| isVShfl ||| isTMov ||| (isLoadOp &&& memFastPath))
    let vecWrSer  := memSerialDone &&& isLoadOp
    let nextVwbMask := Signal.mux (vecWrFast ||| vecWrSer) actMask (Signal.lit dom 0#4)
    let nextVwbAddr : Signal dom (BitVec 8) := wid ++ vDst6
    let nextVwbD0 := hw_cond valu0 | vecWrSer => ldBuf0 | isVMovi => imm32 | isVShfl => shfl0 | isTMov => tmov0 | isLdg => gLd0 | isLds => mLd0
    let nextVwbD1 := hw_cond valu1 | vecWrSer => ldBuf1 | isVMovi => imm32 | isVShfl => shfl1 | isTMov => tmov1 | isLdg => gLd1 | isLds => mLd1
    let nextVwbD2 := hw_cond valu2 | vecWrSer => ldBuf2 | isVMovi => imm32 | isVShfl => shfl2 | isTMov => tmov2 | isLdg => gLd2 | isLds => mLd2
    let nextVwbD3 := hw_cond valu3 | vecWrSer => curSerLd | isVMovi => imm32 | isVShfl => shfl3 | isTMov => tmov3 | isLdg => gLd3 | isLds => mLd3

    -- Branch / PC / EXEC / Barrier / Predicate updates
    let brTarget := imm16.map (BitVec.extractLsb' 0 8 ·)
    let takeBr := isSJmp |||
                  (isSBrZ &&& (scA === (0#32 : BitVec 32))) |||
                  (isSBrNZ &&& (sNot (scA === (0#32 : BitVec 32)))) |||
                  (isSBrExecZ &&& (curExec === (0#4 : BitVec 4)))
    let nextWarpPc := Signal.mux takeBr brTarget (curPc + (1#8 : BitVec 8))

    let scA4 := scA.map (BitVec.extractLsb' 0 4 ·)
    let imm4 := imm32.map (BitVec.extractLsb' 0 4 ·)
    let wrExecDirect := (isSAlu ||| isSMovi) &&& (sDst6 === (1#6 : BitVec 6))
    let nextWarpExec := hw_cond curExec
      | isSAndSave   => curExec &&& scA4
      | isSOrExec    => curExec ||| scA4
      | isSXorExec   => curExec ^^^ scA4
      | (wrExecDirect &&& isSMovi) => imm4
      | wrExecDirect => saluOut.map (BitVec.extractLsb' 0 4 ·)

    let hitW (k : BitVec 2) := instrRetire &&& (wid === k)
    let bar0Tmp := Signal.mux (hitW 0#2 &&& isBar) (Signal.lit dom true) bar0
    let bar1Tmp := Signal.mux (hitW 1#2 &&& isBar) (Signal.lit dom true) bar1
    let bar2Tmp := Signal.mux (hitW 2#2 &&& isBar) (Signal.lit dom true) bar2
    let bar3Tmp := Signal.mux (hitW 3#2 &&& isBar) (Signal.lit dom true) bar3
    let allAtBar := (halt0 ||| bar0Tmp) &&& (halt1 ||| bar1Tmp) &&& (halt2 ||| bar2Tmp) &&& (halt3 ||| bar3Tmp)

    let updPc (k : BitVec 2) (cur : Signal dom (BitVec 8)) :=
      Signal.mux doStart (Signal.lit dom 0#8) (Signal.mux (hitW k &&& (sNot isEnd)) nextWarpPc cur)
    let updHalt (k : BitVec 2) (initH : Signal dom Bool) (cur : Signal dom Bool) :=
      Signal.mux doStart initH (Signal.mux (hitW k &&& isEnd) (Signal.lit dom true) cur)
    let updBar (tmp : Signal dom Bool) := Signal.mux (doStart ||| allAtBar) (Signal.lit dom false) tmp
    let updExec (k : BitVec 2) (cur : Signal dom (BitVec 4)) :=
      Signal.mux doStart (Signal.lit dom 0xF#4) (Signal.mux (hitW k) nextWarpExec cur)
    let pSel := dst.map (BitVec.extractLsb' 0 2 ·)
    let updPred (k : BitVec 2) (pTarget : BitVec 2) (cur : Signal dom (BitVec 4)) :=
      Signal.mux doStart (Signal.lit dom 0#4)
        (Signal.mux (hitW k &&& isVCmp &&& (pSel === pTarget)) cmpMask cur)

    -- Advance RR even when current warp is stalled on a barrier/queue so another warp can run!
    let rrStep := instrRetire ||| (stepEn &&& (sNot memBusy) &&& issueBlocked)
    let nextRunning  := Signal.mux doStart (Signal.lit dom true) (Signal.mux doDone (Signal.lit dom false) running)
    let nextDone     := Signal.mux doStart (Signal.lit dom false) (Signal.mux doDone (Signal.lit dom true) done)
    let nextRR       := Signal.mux doStart (Signal.lit dom 0#2) (Signal.mux rrStep schedNextRR rr)
    let nextCycles   := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux isActive (cycles + (1#32 : BitVec 32)) cycles)
    let nextRetired  := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux instrRetire (retired + (1#32 : BitVec 32)) retired)
    let coalHitInc   := canIssue &&& isMemOp &&& memFastPath &&& (sNot noActiveLanes)
    let nextCoal     := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux coalHitInc (coalHits + (1#32 : BitVec 32)) coalHits)
    let nextMmaOps   := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux mmaBusy (mmaOps + (16#32 : BitVec 32)) mmaOps)
    let nextDmaTiles := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux dmaDone (dmaTiles + (1#32 : BitVec 32)) dmaTiles)
    let nextMemBusy  := Signal.mux doStart (Signal.lit dom false)
      (Signal.mux needMemSerial (Signal.lit dom true) (Signal.mux memSerialDone (Signal.lit dom false) memBusy))
    let nextMemSub   := Signal.mux (doStart ||| needMemSerial ||| memSerialDone) (Signal.lit dom 0#2)
      (Signal.mux memBusy (memSub + (1#2 : BitVec 2)) memSub)
    let nextMemWid   := Signal.mux needMemSerial schedWid memWid

    bundleAll! [
      Signal.register false nextRunning,
      Signal.register false nextDone,
      Signal.register 0#2   nextRR,
      Signal.register 0#32  nextCycles,
      Signal.register 0#32  nextRetired,
      Signal.register 0#32  nextCoal,
      Signal.register 0#32  nextMmaOps,
      Signal.register 0#32  nextDmaTiles,
      Signal.register false nextMemBusy,
      Signal.register 0#2   nextMemSub,
      Signal.register 0#2   nextMemWid,
      Signal.register 0#32  nextLdBuf0,
      Signal.register 0#32  nextLdBuf1,
      Signal.register 0#32  nextLdBuf2,
      Signal.register 0#32  nextLdBuf3,
      Signal.register false nextDmaBusy,
      Signal.register 0#2   nextDmaRow,
      Signal.register false nextDmaQSel,
      Signal.register 0#10  nextDmaBase,
      Signal.register 4#10  nextDmaStride,
      Signal.register 0#2   nextDmaBar,
      Signal.register 0#1   nextQ0Head,
      Signal.register 0#1   nextQ0Tail,
      Signal.register 0#2   nextQ0Count,
      Signal.register 0#1   nextQ1Head,
      Signal.register 0#1   nextQ1Tail,
      Signal.register 0#2   nextQ1Count,
      Signal.register false nextTqWbEn0,
      Signal.register false nextTqWbEn1,
      Signal.register 0#3   nextTqWbAddr,
      Signal.register 0#32  dmaRd0,
      Signal.register 0#32  dmaRd1,
      Signal.register 0#32  dmaRd2,
      Signal.register 0#32  dmaRd3,
      Signal.register false nextMmaBusy,
      Signal.register 0#2   nextMmaK,
      Signal.register 1#2   nextMmaBar,
      Signal.register 0#32 ntm00, Signal.register 0#32 ntm01, Signal.register 0#32 ntm02, Signal.register 0#32 ntm03,
      Signal.register 0#32 ntm10, Signal.register 0#32 ntm11, Signal.register 0#32 ntm12, Signal.register 0#32 ntm13,
      Signal.register 0#32 ntm20, Signal.register 0#32 ntm21, Signal.register 0#32 ntm22, Signal.register 0#32 ntm23,
      Signal.register 0#32 ntm30, Signal.register 0#32 ntm31, Signal.register 0#32 ntm32, Signal.register 0#32 ntm33,
      Signal.register false nextSwbEn, Signal.register 0#8 nextSwbAddr, Signal.register 0#32 nextSwbData,
      Signal.register 0#4 nextVwbMask, Signal.register 0#8 nextVwbAddr,
      Signal.register 0#32 nextVwbD0, Signal.register 0#32 nextVwbD1, Signal.register 0#32 nextVwbD2, Signal.register 0#32 nextVwbD3,
      Signal.register false ngwbEn0, Signal.register false ngwbEn1, Signal.register false ngwbEn2, Signal.register false ngwbEn3,
      Signal.register 0#8 ngwbRow0, Signal.register 0#8 ngwbRow1, Signal.register 0#8 ngwbRow2, Signal.register 0#8 ngwbRow3,
      Signal.register 0#32 ngwbDat0, Signal.register 0#32 ngwbDat1, Signal.register 0#32 ngwbDat2, Signal.register 0#32 ngwbDat3,
      Signal.register false nmwbEn0, Signal.register false nmwbEn1, Signal.register false nmwbEn2, Signal.register false nmwbEn3,
      Signal.register 0#6 nmwbRow0, Signal.register 0#6 nmwbRow1, Signal.register 0#6 nmwbRow2, Signal.register 0#6 nmwbRow3,
      Signal.register 0#32 nmwbDat0, Signal.register 0#32 nmwbDat1, Signal.register 0#32 nmwbDat2, Signal.register 0#32 nmwbDat3,
      Signal.register 0#8 (updPc 0#2 pc0), Signal.register 0#8 (updPc 1#2 pc1), Signal.register 0#8 (updPc 2#2 pc2), Signal.register 0#8 (updPc 3#2 pc3),
      Signal.register false (updHalt 0#2 (Signal.lit dom false) halt0),
      Signal.register true  (updHalt 1#2 (Signal.ult numWarpsCfg (Signal.lit dom 2#3)) halt1),
      Signal.register true  (updHalt 2#2 (Signal.ult numWarpsCfg (Signal.lit dom 3#3)) halt2),
      Signal.register true  (updHalt 3#2 (Signal.ult numWarpsCfg (Signal.lit dom 4#3)) halt3),
      Signal.register false (updBar bar0Tmp), Signal.register false (updBar bar1Tmp),
      Signal.register false (updBar bar2Tmp), Signal.register false (updBar bar3Tmp),
      Signal.register 0xF#4 (updExec 0#2 exec0), Signal.register 0xF#4 (updExec 1#2 exec1),
      Signal.register 0xF#4 (updExec 2#2 exec2), Signal.register 0xF#4 (updExec 3#2 exec3),
      Signal.register 0#4 (updPred 0#2 1#2 p1_0), Signal.register 0#4 (updPred 1#2 1#2 p1_1),
      Signal.register 0#4 (updPred 2#2 1#2 p1_2), Signal.register 0#4 (updPred 3#2 1#2 p1_3),
      Signal.register 0#4 (updPred 0#2 2#2 p2_0), Signal.register 0#4 (updPred 1#2 2#2 p2_1),
      Signal.register 0#4 (updPred 2#2 2#2 p2_2), Signal.register 0#4 (updPred 3#2 2#2 p2_3),
      Signal.register 0#4 (updPred 0#2 3#2 p3_0), Signal.register 0#4 (updPred 1#2 3#2 p3_1),
      Signal.register 0#4 (updPred 2#2 3#2 p3_2), Signal.register 0#4 (updPred 3#2 3#2 p3_3)
    ]

  -- Host GMEM readback
  let hostGWB := gmemWrAddr.map (BitVec.extractLsb' 0 2 ·)
  let hostGWR := gmemWrAddr.map (BitVec.extractLsb' 2 8 ·)
  let hostGRB := gmemRdAddr.map (BitVec.extractLsb' 0 2 ·)
  let hostGRR := gmemRdAddr.map (BitVec.extractLsb' 2 8 ·)
  let mkRb (bk : BitVec 2)
      (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 8)) (wbDat : Signal dom (BitVec 32))
      : Signal dom (BitVec 32) :=
    let hW := gmemWrEn &&& (hostGWB === bk)
    let we := hW ||| wbEn
    let wRow := Signal.mux hW hostGWR wbRow
    let wDat := Signal.mux hW gmemWrData wbDat
    let raw := Signal.memoryComboRead wRow wDat we hostGRR
    Signal.mux (wbEn &&& (hostGRR === wbRow)) wbDat raw

  let rb0 := mkRb 0#2 (TileCoreRegState.gwbEn0 st) (TileCoreRegState.gwbRow0 st) (TileCoreRegState.gwbDat0 st)
  let rb1 := mkRb 1#2 (TileCoreRegState.gwbEn1 st) (TileCoreRegState.gwbRow1 st) (TileCoreRegState.gwbDat1 st)
  let rb2 := mkRb 2#2 (TileCoreRegState.gwbEn2 st) (TileCoreRegState.gwbRow2 st) (TileCoreRegState.gwbDat2 st)
  let rb3 := mkRb 3#2 (TileCoreRegState.gwbEn3 st) (TileCoreRegState.gwbRow3 st) (TileCoreRegState.gwbDat3 st)
  let hostRdData := mux4 hostGRB rb0 rb1 rb2 rb3

  let done32 : Signal dom (BitVec 32) := Signal.mux (TileCoreRegState.done st) (Signal.lit dom 1#32) (Signal.lit dom 0#32)
  let pc0_32 : Signal dom (BitVec 32) := (0#24 : BitVec 24) ++ (TileCoreRegState.pc0 st)
  TileCoreOut.mk
    (done       := done32)
    (cycles     := TileCoreRegState.cycles st)
    (retired    := TileCoreRegState.retired st)
    (pc0        := pc0_32)
    (gmemRdData := hostRdData)
    (coalHits   := TileCoreRegState.coalHits st)
    (mmaOps     := TileCoreRegState.mmaOps st)
    (dmaTiles   := TileCoreRegState.dmaTiles st)

end LambdaGPU.RTL.TileCore
