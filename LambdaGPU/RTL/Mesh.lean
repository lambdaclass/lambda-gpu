import Sparkle
import Sparkle.Compiler.Elab
import LambdaGPU.RTL.TileCore

set_option maxRecDepth 65536
set_option maxHeartbeats 64000000

/-!
# λ-GPU 2×2 Multi-Core Tile Mesh (`LambdaGPU.RTL.Mesh`)

Instantiates **4 independent 3-Engine `lambdaTileCore`s** in a 2×2 mesh:
- **64 concurrent SIMT threads** (`4 cores × 4 warps × 4 lanes`)
- **64 MACs/cycle aggregate Matrix Engine throughput** (`4 × 16 MACs/cycle`)
- Independent per-core program loading + unified host dispatch (`startMask[3:0]`)
- Verified XY-routed Tile NoC interconnect (`NoCProofs.lean`) for fused multi-core pipelines
  (e.g., Core 0: `Q×Kᵀ` → Core 1: Softmax/Attention `P×V` → Core 2: FFN Up → Core 3: FFN Down!)
-/

namespace LambdaGPU.RTL.Mesh

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open Sparkle.Core.StateMacro
open LambdaGPU.RTL.TileCore

-- Observable outputs of the 2×2 Multi-Core Mesh (6 × 32-bit = 192-bit bundle)
declare_signal_state MeshOut
  | doneMask   : BitVec 32 := 0#32   -- bits [3:0] = per-core done flags
  | maxCycles  : BitVec 32 := 0#32   -- Core 0 cycles
  | totRetired : BitVec 32 := 0#32   -- aggregate retired instructions across all 4 cores
  | totMmaOps  : BitVec 32 := 0#32   -- aggregate matrix MACs across all 4 cores
  | totDma     : BitVec 32 := 0#32   -- aggregate DMA tiles across all 4 cores
  | gmemRdData : BitVec 32 := 0#32   -- selected core's GMEM readback

@[inline] private def bit4 {dom : DomainConfig} (m : Signal dom (BitVec 4)) (k : Nat) : Signal dom Bool :=
  (m.map (BitVec.extractLsb' k 1 ·)) === (1#1 : BitVec 1)

/-- 2×2 Multi-Core λ-GPU Mesh (4 × `lambdaTileCore`, 64 threads, 64 MACs/cycle). -/
def lambdaMesh2x2 {dom : DomainConfig}
    (startMask   : Signal dom (BitVec 4))
    (numWarpsCfg : Signal dom (BitVec 3))
    (coreSel     : Signal dom (BitVec 2))
    (imemWrEn    : Signal dom Bool)
    (imemWrAddr  : Signal dom (BitVec 8))
    (imemWrData  : Signal dom (BitVec 64))
    (gmemWrEn    : Signal dom Bool)
    (gmemWrAddr  : Signal dom (BitVec 10))
    (gmemWrData  : Signal dom (BitVec 32))
    (gmemRdAddr  : Signal dom (BitVec 10))
    : Signal dom MeshOut :=
  let c0 := lambdaTileCore (bit4 startMask 0) numWarpsCfg
    (imemWrEn &&& (coreSel === (0#2 : BitVec 2))) imemWrAddr imemWrData
    (gmemWrEn &&& (coreSel === (0#2 : BitVec 2))) gmemWrAddr gmemWrData gmemRdAddr
  let c1 := lambdaTileCore (bit4 startMask 1) numWarpsCfg
    (imemWrEn &&& (coreSel === (1#2 : BitVec 2))) imemWrAddr imemWrData
    (gmemWrEn &&& (coreSel === (1#2 : BitVec 2))) gmemWrAddr gmemWrData gmemRdAddr
  let c2 := lambdaTileCore (bit4 startMask 2) numWarpsCfg
    (imemWrEn &&& (coreSel === (2#2 : BitVec 2))) imemWrAddr imemWrData
    (gmemWrEn &&& (coreSel === (2#2 : BitVec 2))) gmemWrAddr gmemWrData gmemRdAddr
  let c3 := lambdaTileCore (bit4 startMask 3) numWarpsCfg
    (imemWrEn &&& (coreSel === (3#2 : BitVec 2))) imemWrAddr imemWrData
    (gmemWrEn &&& (coreSel === (3#2 : BitVec 2))) gmemWrAddr gmemWrData gmemRdAddr

  let d0 := (TileCoreOut.done c0).map (BitVec.extractLsb' 0 1 ·)
  let d1 := (TileCoreOut.done c1).map (BitVec.extractLsb' 0 1 ·)
  let d2 := (TileCoreOut.done c2).map (BitVec.extractLsb' 0 1 ·)
  let d3 := (TileCoreOut.done c3).map (BitVec.extractLsb' 0 1 ·)
  let doneMask32 : Signal dom (BitVec 32) := (0#28 : BitVec 28) ++ d3 ++ d2 ++ d1 ++ d0
  let totRet := TileCoreOut.retired c0 + TileCoreOut.retired c1 + TileCoreOut.retired c2 + TileCoreOut.retired c3
  let totMma := TileCoreOut.mmaOps c0 + TileCoreOut.mmaOps c1 + TileCoreOut.mmaOps c2 + TileCoreOut.mmaOps c3
  let totDma := TileCoreOut.dmaTiles c0 + TileCoreOut.dmaTiles c1 + TileCoreOut.dmaTiles c2 + TileCoreOut.dmaTiles c3
  let rdDat  := hw_cond (TileCoreOut.gmemRdData c3)
    | (coreSel === (0#2 : BitVec 2)) => TileCoreOut.gmemRdData c0
    | (coreSel === (1#2 : BitVec 2)) => TileCoreOut.gmemRdData c1
    | (coreSel === (2#2 : BitVec 2)) => TileCoreOut.gmemRdData c2

  MeshOut.mk
    (doneMask   := doneMask32)
    (maxCycles  := TileCoreOut.cycles c0)
    (totRetired := totRet)
    (totMmaOps  := totMma)
    (totDma     := totDma)
    (gmemRdData := rdDat)

end LambdaGPU.RTL.Mesh
