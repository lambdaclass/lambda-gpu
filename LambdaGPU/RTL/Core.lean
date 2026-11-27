import Sparkle
import LambdaGPU.Spec.ISA
import LambdaGPU.RTL.ALU
import LambdaGPU.RTL.Decoder

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

/-!
# λ-GPU 4-Lane × 4-Warp SIMT Compute Core (`LambdaGPU.RTL.Core`)

Full synthesizable Sparkle Signal-DSL compute core implementing Phases 1 & 2 of λISA-64:
- **4 Resident Warps** with proven work-conserving Round-Robin Warp Scheduler (`rrSelect4`)
- **Explicit Scalar + Vector Split**:
  - 64 × 32-bit `SGPR`s per warp (2R1W memory + 1-cycle RAW bypass + special regs `s0..s7`)
  - 64 × 32-bit `VGPR`s per lane per warp (3R1W replicated-BRAM per lane + RAW bypass → 1-cycle `V_MAC`/`V_DP4A`!)
- **Unified 8-Bit Operand Namespace**: VGPR / SGPR broadcast / Inline constants + `LANE_ID`
- **Explicit `EXEC` Mask + `P1..P3` Per-Lane Predication** (zero hidden IPDOM stack)
- **Single-Cycle 4-Lane `V_SHFL` Crossbar** (`XOR`, `DOWN`, `UP`, `IDX`)
- **4-Bank Shared Scratchpad SRAM (`LDS`/`STS`)** + **4-Bank Coalescing Global Memory (`LDG`/`STG`)**
  with 1-cycle broadcast/coalesced fast path, automatic bank-conflict serialization fallback,
  and per-bank store-to-load bypass forwarding
- **Block Barrier (`S_BAR`)** across active warps + Hardware Performance Counters (`cycles`, `retired`, `coalHits`)
-/

namespace LambdaGPU.RTL.Core

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open Sparkle.Core.StateMacro
open LambdaGPU.ISA
open LambdaGPU.RTL

-- Core internal architectural register state (74 registers total, zero combinational loops).
declare_signal_state CoreRegState
  | running  : Bool      := false
  | done     : Bool      := false
  | rr       : BitVec 2  := 0#2
  | cycles   : BitVec 32 := 0#32
  | retired  : BitVec 32 := 0#32
  | coalHits : BitVec 32 := 0#32
  | memBusy  : Bool      := false
  | memSub   : BitVec 2  := 0#2
  | memWid   : BitVec 2  := 0#2
  | ldBuf0   : BitVec 32 := 0#32
  | ldBuf1   : BitVec 32 := 0#32
  | ldBuf2   : BitVec 32 := 0#32
  | ldBuf3   : BitVec 32 := 0#32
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
  -- Warp 0..3 PCs (8-bit, 256 instructions)
  | pc0      : BitVec 8  := 0#8
  | pc1      : BitVec 8  := 0#8
  | pc2      : BitVec 8  := 0#8
  | pc3      : BitVec 8  := 0#8
  -- Warp 0..3 halted flags
  | halt0    : Bool      := false
  | halt1    : Bool      := true
  | halt2    : Bool      := true
  | halt3    : Bool      := true
  -- Warp 0..3 barrier wait flags
  | bar0     : Bool      := false
  | bar1     : Bool      := false
  | bar2     : Bool      := false
  | bar3     : Bool      := false
  -- Warp 0..3 EXEC masks (4 lanes)
  | exec0    : BitVec 4  := 0xF#4
  | exec1    : BitVec 4  := 0xF#4
  | exec2    : BitVec 4  := 0xF#4
  | exec3    : BitVec 4  := 0xF#4
  -- Warp 0..3 Predicate P1..P3 masks (4 lanes each)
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

-- Packed observable outputs of the λ-GPU Core (6 × 32-bit = 192-bit bundle).
declare_signal_state CoreOut
  | done       : BitVec 32 := 0#32
  | cycles     : BitVec 32 := 0#32
  | retired    : BitVec 32 := 0#32
  | pc0        : BitVec 32 := 0#32
  | gmemRdData : BitVec 32 := 0#32
  | coalHits   : BitVec 32 := 0#32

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
  let idxXor  := lSig ^^^ arg2
  let idxDown := lSig + arg2
  let idxUp   := lSig - arg2
  let srcIdx  := hw_cond arg2
    | (mode === (0#2 : BitVec 2)) => idxXor
    | (mode === (1#2 : BitVec 2)) => idxDown
    | (mode === (2#2 : BitVec 2)) => idxUp
  mux4 srcIdx v0 v1 v2 v3

/-- Read one 1R1W memory with 1-cycle registered-WB bypass forwarding. -/
@[inline] private def readBypassMem {dom : DomainConfig} {aw : Nat}
    (wbAddr : Signal dom (BitVec aw))
    (wbData : Signal dom (BitVec 32))
    (wbEn   : Signal dom Bool)
    (rAddr  : Signal dom (BitVec aw)) : Signal dom (BitVec 32) :=
  let raw := Signal.memoryComboRead wbAddr wbData wbEn rAddr
  Signal.mux (wbEn &&& (rAddr === wbAddr)) wbData raw

/-- Read a 3R1W lane VGPR bank (3 replicated memories + 1-cycle RAW bypass). -/
@[inline] private def readLaneVgpr3R {dom : DomainConfig}
    (wbAddr : Signal dom (BitVec 8))
    (wbData : Signal dom (BitVec 32))
    (wbEn   : Signal dom Bool)
    (ra0 ra1 ra2 : Signal dom (BitVec 8))
    : Signal dom (BitVec 32) × Signal dom (BitVec 32) × Signal dom (BitVec 32) :=
  (readBypassMem wbAddr wbData wbEn ra0,
   readBypassMem wbAddr wbData wbEn ra1,
   readBypassMem wbAddr wbData wbEn ra2)

/-- Top-level synthesizable λ-GPU 4-Lane × 4-Warp SIMT Compute Core. -/
def lambdaCore {dom : DomainConfig}
    (start       : Signal dom Bool)
    (numWarpsCfg : Signal dom (BitVec 3))
    (imemWrEn    : Signal dom Bool)
    (imemWrAddr  : Signal dom (BitVec 8))
    (imemWrData  : Signal dom (BitVec 64))
    (gmemWrEn    : Signal dom Bool)
    (gmemWrAddr  : Signal dom (BitVec 10))
    (gmemWrData  : Signal dom (BitVec 32))
    (gmemRdAddr  : Signal dom (BitVec 10))
    : Signal dom CoreOut :=
  let st := Signal.loop fun state =>
    let running  := CoreRegState.running state
    let done     := CoreRegState.done state
    let rr       := CoreRegState.rr state
    let cycles   := CoreRegState.cycles state
    let retired  := CoreRegState.retired state
    let coalHits := CoreRegState.coalHits state
    let memBusy  := CoreRegState.memBusy state
    let memSub   := CoreRegState.memSub state
    let memWid   := CoreRegState.memWid state
    let ldBuf0   := CoreRegState.ldBuf0 state
    let ldBuf1   := CoreRegState.ldBuf1 state
    let ldBuf2   := CoreRegState.ldBuf2 state
    let ldBuf3   := CoreRegState.ldBuf3 state
    let swbEn    := CoreRegState.swbEn state
    let swbAddr  := CoreRegState.swbAddr state
    let swbData  := CoreRegState.swbData state
    let vwbMask  := CoreRegState.vwbMask state
    let vwbAddr  := CoreRegState.vwbAddr state
    let vwbD0    := CoreRegState.vwbD0 state
    let vwbD1    := CoreRegState.vwbD1 state
    let vwbD2    := CoreRegState.vwbD2 state
    let vwbD3    := CoreRegState.vwbD3 state
    let gwbEn0   := CoreRegState.gwbEn0 state
    let gwbEn1   := CoreRegState.gwbEn1 state
    let gwbEn2   := CoreRegState.gwbEn2 state
    let gwbEn3   := CoreRegState.gwbEn3 state
    let gwbRow0  := CoreRegState.gwbRow0 state
    let gwbRow1  := CoreRegState.gwbRow1 state
    let gwbRow2  := CoreRegState.gwbRow2 state
    let gwbRow3  := CoreRegState.gwbRow3 state
    let gwbDat0  := CoreRegState.gwbDat0 state
    let gwbDat1  := CoreRegState.gwbDat1 state
    let gwbDat2  := CoreRegState.gwbDat2 state
    let gwbDat3  := CoreRegState.gwbDat3 state
    let mwbEn0   := CoreRegState.mwbEn0 state
    let mwbEn1   := CoreRegState.mwbEn1 state
    let mwbEn2   := CoreRegState.mwbEn2 state
    let mwbEn3   := CoreRegState.mwbEn3 state
    let mwbRow0  := CoreRegState.mwbRow0 state
    let mwbRow1  := CoreRegState.mwbRow1 state
    let mwbRow2  := CoreRegState.mwbRow2 state
    let mwbRow3  := CoreRegState.mwbRow3 state
    let mwbDat0  := CoreRegState.mwbDat0 state
    let mwbDat1  := CoreRegState.mwbDat1 state
    let mwbDat2  := CoreRegState.mwbDat2 state
    let mwbDat3  := CoreRegState.mwbDat3 state
    let pc0      := CoreRegState.pc0 state
    let pc1      := CoreRegState.pc1 state
    let pc2      := CoreRegState.pc2 state
    let pc3      := CoreRegState.pc3 state
    let halt0    := CoreRegState.halt0 state
    let halt1    := CoreRegState.halt1 state
    let halt2    := CoreRegState.halt2 state
    let halt3    := CoreRegState.halt3 state
    let bar0     := CoreRegState.bar0 state
    let bar1     := CoreRegState.bar1 state
    let bar2     := CoreRegState.bar2 state
    let bar3     := CoreRegState.bar3 state
    let exec0    := CoreRegState.exec0 state
    let exec1    := CoreRegState.exec1 state
    let exec2    := CoreRegState.exec2 state
    let exec3    := CoreRegState.exec3 state
    let p1_0     := CoreRegState.p1_0 state
    let p1_1     := CoreRegState.p1_1 state
    let p1_2     := CoreRegState.p1_2 state
    let p1_3     := CoreRegState.p1_3 state
    let p2_0     := CoreRegState.p2_0 state
    let p2_1     := CoreRegState.p2_1 state
    let p2_2     := CoreRegState.p2_2 state
    let p2_3     := CoreRegState.p2_3 state
    let p3_0     := CoreRegState.p3_0 state
    let p3_1     := CoreRegState.p3_1 state
    let p3_2     := CoreRegState.p3_2 state
    let p3_3     := CoreRegState.p3_3 state

    -- Launch / active control
    let doStart  := start &&& (sNot running) &&& (sNot done)
    let isActive := running &&& (sNot done)
    let allHalted := halt0 &&& halt1 &&& halt2 &&& halt3
    let pendingGwb := gwbEn0 ||| gwbEn1 ||| gwbEn2 ||| gwbEn3
    let doDone   := isActive &&& allHalted &&& (sNot pendingGwb) &&& (sNot memBusy)

    -- 4-Warp Round-Robin Warp Scheduler (matches proven `rrSelect4`)
    let rdy0 := (sNot halt0) &&& (sNot bar0)
    let rdy1 := (sNot halt1) &&& (sNot bar1)
    let rdy2 := (sNot halt2) &&& (sNot bar2)
    let rdy3 := (sNot halt3) &&& (sNot bar3)
    let rdyAt (w : Signal dom (BitVec 2)) : Signal dom Bool := mux4 w rdy0 rdy1 rdy2 rdy3
    let w1 := rr + (1#2 : BitVec 2)
    let w2 := rr + (2#2 : BitVec 2)
    let w3 := rr + (3#2 : BitVec 2)
    let c0 := rdyAt rr
    let c1 := rdyAt w1
    let c2 := rdyAt w2
    let c3 := rdyAt w3
    let schedValid  := c0 ||| c1 ||| c2 ||| c3
    let schedWid    := hw_cond rr | c0 => rr | c1 => w1 | c2 => w2 | c3 => w3
    let schedNextRR := hw_cond rr | c0 => w1 | c1 => w2 | c2 => w3 | c3 => rr

    let wid    := Signal.mux memBusy memWid schedWid
    let stepEn := isActive &&& (memBusy ||| schedValid)

    -- Selected warp state
    let curPc   := mux4 wid pc0 pc1 pc2 pc3
    let curExec := mux4 wid exec0 exec1 exec2 exec3
    let curP1   := mux4 wid p1_0 p1_1 p1_2 p1_3
    let curP2   := mux4 wid p2_0 p2_1 p2_2 p2_3
    let curP3   := mux4 wid p3_0 p3_1 p3_2 p3_3

    -- Fetch & Decode 64-bit λISA-64 instruction
    let inst   := Signal.memoryComboRead imemWrAddr imemWrData imemWrEn curPc
    let pred   := decPred inst
    let op     := decOpcode inst
    let dst    := decDst inst
    let src0   := decSrc0 inst
    let src1   := decSrc1 inst
    let src2   := decSrc2 inst
    let imm16  := decImm16 inst
    let imm32  := decImm32 inst
    let simm16 := sext16to32 imm16

    -- Active lane mask (proven `activeMaskSig`)
    let actMask := activeMaskSig curExec curP1 curP2 curP3 pred
    let act0 := bit4 actMask 0
    let act1 := bit4 actMask 1
    let act2 := bit4 actMask 2
    let act3 := bit4 actMask 3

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

    let blockDim32 : Signal dom (BitVec 32) := (0#27 : BitVec 27) ++ numWarpsCfg ++ (0#2 : BitVec 2)

    -- Scalar Register File (3R1W for src0/src1/src2 with 1-cycle bypass)
    let sIdx0 := src0.map (BitVec.extractLsb' 0 6 ·)
    let sIdx1 := src1.map (BitVec.extractLsb' 0 6 ·)
    let sIdx2 := src2.map (BitVec.extractLsb' 0 6 ·)
    let sDst6 := dst.map (BitVec.extractLsb' 0 6 ·)
    let sVal0 := resolveSgprVal sIdx0 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx0)) curExec wid blockDim32 cycles
    let sVal1 := resolveSgprVal sIdx1 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx1)) curExec wid blockDim32 cycles
    let sVal2 := resolveSgprVal sIdx2 (readBypassMem swbAddr swbData swbEn (wid ++ sIdx2)) curExec wid blockDim32 cycles

    -- Vector Register Files: 4 Lanes × 3R1W replicated memories + 1-cycle RAW bypass
    let vIdx0 := src0.map (BitVec.extractLsb' 0 6 ·)
    let vIdx1 := src1.map (BitVec.extractLsb' 0 6 ·)
    let vIdx2 := src2.map (BitVec.extractLsb' 0 6 ·)
    let vDst6 := dst.map (BitVec.extractLsb' 0 6 ·)
    let vra0 : Signal dom (BitVec 8) := wid ++ vIdx0
    let vra1 : Signal dom (BitVec 8) := wid ++ vIdx1
    let vra2 : Signal dom (BitVec 8) := wid ++ vIdx2
    let vwe0 := bit4 vwbMask 0
    let vwe1 := bit4 vwbMask 1
    let vwe2 := bit4 vwbMask 2
    let vwe3 := bit4 vwbMask 3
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

    -- Unified 8-bit operand resolution (VGPR / SGPR broadcast / inline const / LANE_ID)
    let scA := resolveScOpnd src0 vr0_0 sVal0
    let scB := resolveScOpnd src1 vr0_1 sVal1

    let l0A := resolveVecOpnd src0 vr0_0 sVal0 0#32
    let l0B := resolveVecOpnd src1 vr0_1 sVal1 0#32
    let l0C := resolveVecOpnd src2 vr0_2 sVal2 0#32
    let l1A := resolveVecOpnd src0 vr1_0 sVal0 1#32
    let l1B := resolveVecOpnd src1 vr1_1 sVal1 1#32
    let l1C := resolveVecOpnd src2 vr1_2 sVal2 1#32
    let l2A := resolveVecOpnd src0 vr2_0 sVal0 2#32
    let l2B := resolveVecOpnd src1 vr2_1 sVal1 2#32
    let l2C := resolveVecOpnd src2 vr2_2 sVal2 2#32
    let l3A := resolveVecOpnd src0 vr3_0 sVal0 3#32
    let l3B := resolveVecOpnd src1 vr3_1 sVal1 3#32
    let l3C := resolveVecOpnd src2 vr3_2 sVal2 3#32

    -- Scalar ALU execution
    let saluOut := saluSig op scA scB
    let exec32 : Signal dom (BitVec 32) := (0#28 : BitVec 28) ++ curExec
    let nextSwbEn := stepEn &&& (sNot memBusy) &&& (isSAlu ||| isSMovi ||| isSAndSave) &&&
                     (sNot (sDst6 === (0#6 : BitVec 6))) &&& (sNot (sDst6 === (1#6 : BitVec 6)))
    let nextSwbAddr : Signal dom (BitVec 8) := wid ++ sDst6
    let nextSwbData := hw_cond saluOut
      | isSMovi    => imm32
      | isSAndSave => exec32

    -- 4-Lane Vector ALU + V_SHFL execution
    let valu0 := valuSig op l0A l0B l0C
    let valu1 := valuSig op l1A l1B l1C
    let valu2 := valuSig op l2A l2B l2C
    let valu3 := valuSig op l3A l3B l3C

    let shflMode := imm16.map (BitVec.extractLsb' 0 2 ·)
    let shfl0 := shflLaneVal 0#2 shflMode (l0B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl1 := shflLaneVal 1#2 shflMode (l1B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl2 := shflLaneVal 2#2 shflMode (l2B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A
    let shfl3 := shflLaneVal 3#2 shflMode (l3B.map (BitVec.extractLsb' 0 2 ·)) l0A l1A l2A l3A

    -- Vector Compare (writes P1 / P2 / P3)
    let cmpLane (a b : Signal dom (BitVec 32)) (act : Signal dom Bool) : Signal dom (BitVec 1) :=
      let hit := hw_cond (Signal.lit dom false)
        | isVCmpEq  => a === b
        | isVCmpLt  => Signal.slt a b
        | isVCmpUlt => Signal.ult a b
      Signal.mux (hit &&& act) (Signal.lit dom 1#1) (Signal.lit dom 0#1)
    let cmpMask : Signal dom (BitVec 4) :=
      (cmpLane l3A l3B act3) ++ (cmpLane l2A l2B act2) ++ (cmpLane l1A l1B act1) ++ (cmpLane l0A l0B act0)

    -- Memory Address Calculation (indexed `src0 + src1 + sext(imm16)`)
    let addr0 := l0A + l0B + simm16
    let addr1 := l1A + l1B + simm16
    let addr2 := l2A + l2B + simm16
    let addr3 := l3A + l3B + simm16

    -- 4-Bank Coalescing & Broadcast Analysis
    let b0 := addr0.map (BitVec.extractLsb' 0 2 ·)
    let b1 := addr1.map (BitVec.extractLsb' 0 2 ·)
    let b2 := addr2.map (BitVec.extractLsb' 0 2 ·)
    let b3 := addr3.map (BitVec.extractLsb' 0 2 ·)
    let conf01 := act0 &&& act1 &&& (b0 === b1)
    let conf02 := act0 &&& act2 &&& (b0 === b2)
    let conf03 := act0 &&& act3 &&& (b0 === b3)
    let conf12 := act1 &&& act2 &&& (b1 === b2)
    let conf13 := act1 &&& act3 &&& (b1 === b3)
    let conf23 := act2 &&& act3 &&& (b2 === b3)
    let hasBankConflict := conf01 ||| conf02 ||| conf03 ||| conf12 ||| conf13 ||| conf23
    let isBroadcastLoad := isLoadOp &&& (addr0 === addr1) &&& (addr1 === addr2) &&& (addr2 === addr3)
    let noActiveLanes   := actMask === (0#4 : BitVec 4)
    let memFastPath     := noActiveLanes ||| isBroadcastLoad ||| (sNot hasBankConflict)
    let needMemSerial   := stepEn &&& (sNot memBusy) &&& isMemOp &&& (sNot memFastPath)
    let memSerialDone   := memBusy &&& (memSub === (3#2 : BitVec 2))
    let instrRetire     := stepEn &&& ((sNot memBusy &&& (sNot needMemSerial)) ||| memSerialDone)

    -- Active lane address/data during serialized fallback
    let serAddr := mux4 memSub addr0 addr1 addr2 addr3
    let serDat  := mux4 memSub l0C l1C l2C l3C
    let serAct  := mux4 memSub act0 act1 act2 act3
    let serBank := serAddr.map (BitVec.extractLsb' 0 2 ·)

    -- GMEM 4-bank rows (10-bit addr = 8-bit row + 2-bit bank)
    let gr0 := addr0.map (BitVec.extractLsb' 2 8 ·)
    let gr1 := addr1.map (BitVec.extractLsb' 2 8 ·)
    let gr2 := addr2.map (BitVec.extractLsb' 2 8 ·)
    let gr3 := addr3.map (BitVec.extractLsb' 2 8 ·)
    let serGRow := serAddr.map (BitVec.extractLsb' 2 8 ·)
    let hostGWB := gmemWrAddr.map (BitVec.extractLsb' 0 2 ·)
    let hostGWR := gmemWrAddr.map (BitVec.extractLsb' 2 8 ·)
    let hostGRB := gmemRdAddr.map (BitVec.extractLsb' 0 2 ·)
    let hostGRR := gmemRdAddr.map (BitVec.extractLsb' 2 8 ·)

    -- Build 4 GMEM banks with registered-WB + host-preload + store-to-load bypass
    let mkGmemBank (bk : BitVec 2)
        (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 8)) (wbDat : Signal dom (BitVec 32))
        : Signal dom (BitVec 32) :=
      let hW := gmemWrEn &&& (hostGWB === bk)
      let we := hW ||| wbEn
      let wRow := Signal.mux hW hostGWR wbRow
      let wDat := Signal.mux hW gmemWrData wbDat
      let coreRRow := Signal.mux memBusy serGRow
        (hw_cond gr0
          | (act0 &&& (b0 === bk)) => gr0
          | (act1 &&& (b1 === bk)) => gr1
          | (act2 &&& (b2 === bk)) => gr2
          | (act3 &&& (b3 === bk)) => gr3)
      let rRow := Signal.mux isActive coreRRow hostGRR
      let raw := Signal.memoryComboRead wRow wDat we rRow
      Signal.mux (wbEn &&& (rRow === wbRow)) wbDat raw

    let gq0 := mkGmemBank 0#2 gwbEn0 gwbRow0 gwbDat0
    let gq1 := mkGmemBank 1#2 gwbEn1 gwbRow1 gwbDat1
    let gq2 := mkGmemBank 2#2 gwbEn2 gwbRow2 gwbDat2
    let gq3 := mkGmemBank 3#2 gwbEn3 gwbRow3 gwbDat3

    let gLd0 := Signal.mux isBroadcastLoad (mux4 b0 gq0 gq1 gq2 gq3) (mux4 b0 gq0 gq1 gq2 gq3)
    let gLd1 := Signal.mux isBroadcastLoad gLd0 (mux4 b1 gq0 gq1 gq2 gq3)
    let gLd2 := Signal.mux isBroadcastLoad gLd0 (mux4 b2 gq0 gq1 gq2 gq3)
    let gLd3 := Signal.mux isBroadcastLoad gLd0 (mux4 b3 gq0 gq1 gq2 gq3)
    let gSerLd := mux4 serBank gq0 gq1 gq2 gq3

    -- Next-cycle GMEM per-bank store writeback (no tuple pattern matching)
    let fastStG := stepEn &&& (sNot memBusy) &&& isStg &&& memFastPath
    let mkNextGwbEn (bk : BitVec 2) : Signal dom Bool :=
      (memBusy &&& isStg &&& serAct &&& (serBank === bk)) |||
      (fastStG &&& act0 &&& (b0 === bk)) |||
      (fastStG &&& act1 &&& (b1 === bk)) |||
      (fastStG &&& act2 &&& (b2 === bk)) |||
      (fastStG &&& act3 &&& (b3 === bk))
    let mkNextGwbRow (bk : BitVec 2) : Signal dom (BitVec 8) :=
      hw_cond gr0
        | (memBusy &&& isStg &&& serAct &&& (serBank === bk)) => serGRow
        | (fastStG &&& act0 &&& (b0 === bk)) => gr0
        | (fastStG &&& act1 &&& (b1 === bk)) => gr1
        | (fastStG &&& act2 &&& (b2 === bk)) => gr2
        | (fastStG &&& act3 &&& (b3 === bk)) => gr3
    let mkNextGwbDat (bk : BitVec 2) : Signal dom (BitVec 32) :=
      hw_cond l0C
        | (memBusy &&& isStg &&& serAct &&& (serBank === bk)) => serDat
        | (fastStG &&& act0 &&& (b0 === bk)) => l0C
        | (fastStG &&& act1 &&& (b1 === bk)) => l1C
        | (fastStG &&& act2 &&& (b2 === bk)) => l2C
        | (fastStG &&& act3 &&& (b3 === bk)) => l3C
    let ngwbEn0 := mkNextGwbEn 0#2; let ngwbRow0 := mkNextGwbRow 0#2; let ngwbDat0 := mkNextGwbDat 0#2
    let ngwbEn1 := mkNextGwbEn 1#2; let ngwbRow1 := mkNextGwbRow 1#2; let ngwbDat1 := mkNextGwbDat 1#2
    let ngwbEn2 := mkNextGwbEn 2#2; let ngwbRow2 := mkNextGwbRow 2#2; let ngwbDat2 := mkNextGwbDat 2#2
    let ngwbEn3 := mkNextGwbEn 3#2; let ngwbRow3 := mkNextGwbRow 3#2; let ngwbDat3 := mkNextGwbDat 3#2

    -- SMEM 4-bank rows (8-bit addr = 6-bit row + 2-bit bank)
    let mr0 := addr0.map (BitVec.extractLsb' 2 6 ·)
    let mr1 := addr1.map (BitVec.extractLsb' 2 6 ·)
    let mr2 := addr2.map (BitVec.extractLsb' 2 6 ·)
    let mr3 := addr3.map (BitVec.extractLsb' 2 6 ·)
    let serMRow := serAddr.map (BitVec.extractLsb' 2 6 ·)

    let mkSmemBank (bk : BitVec 2)
        (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 6)) (wbDat : Signal dom (BitVec 32))
        : Signal dom (BitVec 32) :=
      let rRow := Signal.mux memBusy serMRow
        (hw_cond mr0
          | (act0 &&& (b0 === bk)) => mr0
          | (act1 &&& (b1 === bk)) => mr1
          | (act2 &&& (b2 === bk)) => mr2
          | (act3 &&& (b3 === bk)) => mr3)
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

    let fastStM := stepEn &&& (sNot memBusy) &&& isSts &&& memFastPath
    let mkNextMwbEn (bk : BitVec 2) : Signal dom Bool :=
      (memBusy &&& isSts &&& serAct &&& (serBank === bk)) |||
      (fastStM &&& act0 &&& (b0 === bk)) |||
      (fastStM &&& act1 &&& (b1 === bk)) |||
      (fastStM &&& act2 &&& (b2 === bk)) |||
      (fastStM &&& act3 &&& (b3 === bk))
    let mkNextMwbRow (bk : BitVec 2) : Signal dom (BitVec 6) :=
      hw_cond mr0
        | (memBusy &&& isSts &&& serAct &&& (serBank === bk)) => serMRow
        | (fastStM &&& act0 &&& (b0 === bk)) => mr0
        | (fastStM &&& act1 &&& (b1 === bk)) => mr1
        | (fastStM &&& act2 &&& (b2 === bk)) => mr2
        | (fastStM &&& act3 &&& (b3 === bk)) => mr3
    let mkNextMwbDat (bk : BitVec 2) : Signal dom (BitVec 32) :=
      hw_cond l0C
        | (memBusy &&& isSts &&& serAct &&& (serBank === bk)) => serDat
        | (fastStM &&& act0 &&& (b0 === bk)) => l0C
        | (fastStM &&& act1 &&& (b1 === bk)) => l1C
        | (fastStM &&& act2 &&& (b2 === bk)) => l2C
        | (fastStM &&& act3 &&& (b3 === bk)) => l3C
    let nmwbEn0 := mkNextMwbEn 0#2; let nmwbRow0 := mkNextMwbRow 0#2; let nmwbDat0 := mkNextMwbDat 0#2
    let nmwbEn1 := mkNextMwbEn 1#2; let nmwbRow1 := mkNextMwbRow 1#2; let nmwbDat1 := mkNextMwbDat 1#2
    let nmwbEn2 := mkNextMwbEn 2#2; let nmwbRow2 := mkNextMwbRow 2#2; let nmwbDat2 := mkNextMwbDat 2#2
    let nmwbEn3 := mkNextMwbEn 3#2; let nmwbRow3 := mkNextMwbRow 3#2; let nmwbDat3 := mkNextMwbDat 3#2

    -- Serialized load buffer capture
    let curSerLd := Signal.mux isLdg gSerLd mSerLd
    let nextLdBuf0 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (0#2 : BitVec 2))) curSerLd ldBuf0
    let nextLdBuf1 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (1#2 : BitVec 2))) curSerLd ldBuf1
    let nextLdBuf2 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (2#2 : BitVec 2))) curSerLd ldBuf2
    let nextLdBuf3 := Signal.mux (memBusy &&& isLoadOp &&& (memSub === (3#2 : BitVec 2))) curSerLd ldBuf3

    -- Next-cycle Vector WB (from VALU, V_MOVI, V_SHFL, fast LDG/LDS, or serialized LDG/LDS commit)
    let vecWrFast := stepEn &&& (sNot memBusy) &&& (isVAlu ||| isVMovi ||| isVShfl ||| (isLoadOp &&& memFastPath))
    let vecWrSer  := memSerialDone &&& isLoadOp
    let nextVwbMask := Signal.mux (vecWrFast ||| vecWrSer) actMask (Signal.lit dom 0#4)
    let nextVwbAddr : Signal dom (BitVec 8) := wid ++ vDst6
    let nextVwbD0 := hw_cond valu0
      | vecWrSer => ldBuf0
      | isVMovi  => imm32
      | isVShfl  => shfl0
      | isLdg    => gLd0
      | isLds    => mLd0
    let nextVwbD1 := hw_cond valu1
      | vecWrSer => ldBuf1
      | isVMovi  => imm32
      | isVShfl  => shfl1
      | isLdg    => gLd1
      | isLds    => mLd1
    let nextVwbD2 := hw_cond valu2
      | vecWrSer => ldBuf2
      | isVMovi  => imm32
      | isVShfl  => shfl2
      | isLdg    => gLd2
      | isLds    => mLd2
    let nextVwbD3 := hw_cond valu3
      | vecWrSer => curSerLd
      | isVMovi  => imm32
      | isVShfl  => shfl3
      | isLdg    => gLd3
      | isLds    => mLd3

    -- Branch & PC update for active warp
    let brTarget := imm16.map (BitVec.extractLsb' 0 8 ·)
    let takeBr := isSJmp |||
                  (isSBrZ &&& (scA === (0#32 : BitVec 32))) |||
                  (isSBrNZ &&& (sNot (scA === (0#32 : BitVec 32)))) |||
                  (isSBrExecZ &&& (curExec === (0#4 : BitVec 4)))
    let nextWarpPc := Signal.mux takeBr brTarget (curPc + (1#8 : BitVec 8))

    -- EXEC mask update (`S_AND_SAVEEXEC`, `S_OR_EXEC`, `S_XOR_EXEC`, or `S_MOV`/`S_MOVI` targeting s1)
    let scA4 := scA.map (BitVec.extractLsb' 0 4 ·)
    let imm4 := imm32.map (BitVec.extractLsb' 0 4 ·)
    let wrExecDirect := (isSAlu ||| isSMovi) &&& (sDst6 === (1#6 : BitVec 6))
    let nextWarpExec := hw_cond curExec
      | isSAndSave   => curExec &&& scA4
      | isSOrExec    => curExec ||| scA4
      | isSXorExec   => curExec ^^^ scA4
      | (wrExecDirect &&& isSMovi) => imm4
      | wrExecDirect => saluOut.map (BitVec.extractLsb' 0 4 ·)

    -- Barrier release check: all non-halted warps at barrier
    let hitW (k : BitVec 2) := instrRetire &&& (wid === k)
    let bar0Tmp := Signal.mux (hitW 0#2 &&& isBar) (Signal.lit dom true) bar0
    let bar1Tmp := Signal.mux (hitW 1#2 &&& isBar) (Signal.lit dom true) bar1
    let bar2Tmp := Signal.mux (hitW 2#2 &&& isBar) (Signal.lit dom true) bar2
    let bar3Tmp := Signal.mux (hitW 3#2 &&& isBar) (Signal.lit dom true) bar3
    let allAtBar := (halt0 ||| bar0Tmp) &&& (halt1 ||| bar1Tmp) &&& (halt2 ||| bar2Tmp) &&& (halt3 ||| bar3Tmp)

    -- Per-warp next-state helper
    let updPc (k : BitVec 2) (cur : Signal dom (BitVec 8)) :=
      Signal.mux doStart (Signal.lit dom 0#8)
        (Signal.mux (hitW k &&& (sNot isEnd)) nextWarpPc cur)
    let updHalt (k : BitVec 2) (initH : Signal dom Bool) (cur : Signal dom Bool) :=
      Signal.mux doStart initH (Signal.mux (hitW k &&& isEnd) (Signal.lit dom true) cur)
    let updBar (tmp : Signal dom Bool) :=
      Signal.mux (doStart ||| allAtBar) (Signal.lit dom false) tmp
    let updExec (k : BitVec 2) (cur : Signal dom (BitVec 4)) :=
      Signal.mux doStart (Signal.lit dom 0xF#4)
        (Signal.mux (hitW k) nextWarpExec cur)
    let pSel := dst.map (BitVec.extractLsb' 0 2 ·)
    let updPred (k : BitVec 2) (pTarget : BitVec 2) (cur : Signal dom (BitVec 4)) :=
      Signal.mux doStart (Signal.lit dom 0#4)
        (Signal.mux (hitW k &&& isVCmp &&& (pSel === pTarget)) cmpMask cur)

    -- Next-cycle core control registers
    let nextRunning := Signal.mux doStart (Signal.lit dom true) (Signal.mux doDone (Signal.lit dom false) running)
    let nextDone    := Signal.mux doStart (Signal.lit dom false) (Signal.mux doDone (Signal.lit dom true) done)
    let nextRR      := Signal.mux doStart (Signal.lit dom 0#2) (Signal.mux instrRetire schedNextRR rr)
    let nextCycles  := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux isActive (cycles + (1#32 : BitVec 32)) cycles)
    let nextRetired := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux instrRetire (retired + (1#32 : BitVec 32)) retired)
    let coalHitInc  := stepEn &&& (sNot memBusy) &&& isMemOp &&& memFastPath &&& (sNot noActiveLanes)
    let nextCoal    := Signal.mux doStart (Signal.lit dom 0#32) (Signal.mux coalHitInc (coalHits + (1#32 : BitVec 32)) coalHits)
    let nextMemBusy := Signal.mux doStart (Signal.lit dom false)
      (Signal.mux needMemSerial (Signal.lit dom true) (Signal.mux memSerialDone (Signal.lit dom false) memBusy))
    let nextMemSub  := Signal.mux (doStart ||| needMemSerial ||| memSerialDone) (Signal.lit dom 0#2)
      (Signal.mux memBusy (memSub + (1#2 : BitVec 2)) memSub)
    let nextMemWid  := Signal.mux needMemSerial schedWid memWid

    bundleAll! [
      Signal.register false nextRunning,
      Signal.register false nextDone,
      Signal.register 0#2   nextRR,
      Signal.register 0#32  nextCycles,
      Signal.register 0#32  nextRetired,
      Signal.register 0#32  nextCoal,
      Signal.register false nextMemBusy,
      Signal.register 0#2   nextMemSub,
      Signal.register 0#2   nextMemWid,
      Signal.register 0#32  nextLdBuf0,
      Signal.register 0#32  nextLdBuf1,
      Signal.register 0#32  nextLdBuf2,
      Signal.register 0#32  nextLdBuf3,
      Signal.register false nextSwbEn,
      Signal.register 0#8   nextSwbAddr,
      Signal.register 0#32  nextSwbData,
      Signal.register 0#4   nextVwbMask,
      Signal.register 0#8   nextVwbAddr,
      Signal.register 0#32  nextVwbD0,
      Signal.register 0#32  nextVwbD1,
      Signal.register 0#32  nextVwbD2,
      Signal.register 0#32  nextVwbD3,
      Signal.register false ngwbEn0,
      Signal.register false ngwbEn1,
      Signal.register false ngwbEn2,
      Signal.register false ngwbEn3,
      Signal.register 0#8   ngwbRow0,
      Signal.register 0#8   ngwbRow1,
      Signal.register 0#8   ngwbRow2,
      Signal.register 0#8   ngwbRow3,
      Signal.register 0#32  ngwbDat0,
      Signal.register 0#32  ngwbDat1,
      Signal.register 0#32  ngwbDat2,
      Signal.register 0#32  ngwbDat3,
      Signal.register false nmwbEn0,
      Signal.register false nmwbEn1,
      Signal.register false nmwbEn2,
      Signal.register false nmwbEn3,
      Signal.register 0#6   nmwbRow0,
      Signal.register 0#6   nmwbRow1,
      Signal.register 0#6   nmwbRow2,
      Signal.register 0#6   nmwbRow3,
      Signal.register 0#32  nmwbDat0,
      Signal.register 0#32  nmwbDat1,
      Signal.register 0#32  nmwbDat2,
      Signal.register 0#32  nmwbDat3,
      Signal.register 0#8   (updPc 0#2 pc0),
      Signal.register 0#8   (updPc 1#2 pc1),
      Signal.register 0#8   (updPc 2#2 pc2),
      Signal.register 0#8   (updPc 3#2 pc3),
      Signal.register false (updHalt 0#2 (Signal.lit dom false) halt0),
      Signal.register true  (updHalt 1#2 (Signal.ult numWarpsCfg (Signal.lit dom 2#3)) halt1),
      Signal.register true  (updHalt 2#2 (Signal.ult numWarpsCfg (Signal.lit dom 3#3)) halt2),
      Signal.register true  (updHalt 3#2 (Signal.ult numWarpsCfg (Signal.lit dom 4#3)) halt3),
      Signal.register false (updBar bar0Tmp),
      Signal.register false (updBar bar1Tmp),
      Signal.register false (updBar bar2Tmp),
      Signal.register false (updBar bar3Tmp),
      Signal.register 0xF#4 (updExec 0#2 exec0),
      Signal.register 0xF#4 (updExec 1#2 exec1),
      Signal.register 0xF#4 (updExec 2#2 exec2),
      Signal.register 0xF#4 (updExec 3#2 exec3),
      Signal.register 0#4   (updPred 0#2 1#2 p1_0),
      Signal.register 0#4   (updPred 1#2 1#2 p1_1),
      Signal.register 0#4   (updPred 2#2 1#2 p1_2),
      Signal.register 0#4   (updPred 3#2 1#2 p1_3),
      Signal.register 0#4   (updPred 0#2 2#2 p2_0),
      Signal.register 0#4   (updPred 1#2 2#2 p2_1),
      Signal.register 0#4   (updPred 2#2 2#2 p2_2),
      Signal.register 0#4   (updPred 3#2 2#2 p2_3),
      Signal.register 0#4   (updPred 0#2 3#2 p3_0),
      Signal.register 0#4   (updPred 1#2 3#2 p3_1),
      Signal.register 0#4   (updPred 2#2 3#2 p3_2),
      Signal.register 0#4   (updPred 3#2 3#2 p3_3)
    ]

  -- Host GMEM readback (mirroring the 4 GMEM banks outside loop for clean output extraction)
  let hostGWB := gmemWrAddr.map (BitVec.extractLsb' 0 2 ·)
  let hostGWR := gmemWrAddr.map (BitVec.extractLsb' 2 8 ·)
  let hostGRB := gmemRdAddr.map (BitVec.extractLsb' 0 2 ·)
  let hostGRR := gmemRdAddr.map (BitVec.extractLsb' 2 8 ·)
  let mkReadbackBank (bk : BitVec 2)
      (wbEn : Signal dom Bool) (wbRow : Signal dom (BitVec 8)) (wbDat : Signal dom (BitVec 32))
      : Signal dom (BitVec 32) :=
    let hW := gmemWrEn &&& (hostGWB === bk)
    let we := hW ||| wbEn
    let wRow := Signal.mux hW hostGWR wbRow
    let wDat := Signal.mux hW gmemWrData wbDat
    let raw := Signal.memoryComboRead wRow wDat we hostGRR
    Signal.mux (wbEn &&& (hostGRR === wbRow)) wbDat raw

  let rb0 := mkReadbackBank 0#2 (CoreRegState.gwbEn0 st) (CoreRegState.gwbRow0 st) (CoreRegState.gwbDat0 st)
  let rb1 := mkReadbackBank 1#2 (CoreRegState.gwbEn1 st) (CoreRegState.gwbRow1 st) (CoreRegState.gwbDat1 st)
  let rb2 := mkReadbackBank 2#2 (CoreRegState.gwbEn2 st) (CoreRegState.gwbRow2 st) (CoreRegState.gwbDat2 st)
  let rb3 := mkReadbackBank 3#2 (CoreRegState.gwbEn3 st) (CoreRegState.gwbRow3 st) (CoreRegState.gwbDat3 st)
  let hostRdData := mux4 hostGRB rb0 rb1 rb2 rb3

  let done32 : Signal dom (BitVec 32) := Signal.mux (CoreRegState.done st) (Signal.lit dom 1#32) (Signal.lit dom 0#32)
  let pc0_32 : Signal dom (BitVec 32) := (0#24 : BitVec 24) ++ (CoreRegState.pc0 st)
  CoreOut.mk
    (done       := done32)
    (cycles     := CoreRegState.cycles st)
    (retired    := CoreRegState.retired st)
    (pc0        := pc0_32)
    (gmemRdData := hostRdData)
    (coalHits   := CoreRegState.coalHits st)

end LambdaGPU.RTL.Core
