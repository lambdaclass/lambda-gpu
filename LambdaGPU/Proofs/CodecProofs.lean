import Std.Tactic.BVDecide
import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm

/-!
# λISA-64 Codec & Mask Formal Proofs (`LambdaGPU.Proofs.CodecProofs`)

Zero-`sorry` machine-checked proofs for:
1. Exact bijection between `InstrWord` and `BitVec 64` (`decodeRaw ∘ encodeRaw = id` and `encodeRaw ∘ decodeRaw = id`)
2. 32-bit immediate round-trip for `mkMovi`
3. Effective lane mask (`EXEC` + 3-bit `pred`) soundness & divergence partition properties
-/

namespace LambdaGPU.Proofs

open LambdaGPU.ISA
open LambdaGPU.Asm

/-- Every `InstrWord` round-trips identically through 64-bit encoding and decoding. -/
theorem decodeRaw_encodeRaw (w : InstrWord) :
    decodeRaw (encodeRaw w) = w := by
  cases w with
  | mk waitMask depBar pred opcode dst src0 src1 src2 imm16 =>
    simp only [decodeRaw, encodeRaw, InstrWord.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> bv_decide

/-- Every 64-bit machine word re-encodes identically after decoding (total bijection). -/
theorem encodeRaw_decodeRaw (bits : BitVec 64) :
    encodeRaw (decodeRaw bits) = bits := by
  unfold encodeRaw decodeRaw
  bv_decide

/-- `mkMovi` faithfully packs and unpacks every 32-bit immediate. -/
theorem mkMovi_imm32 (op : BitVec 8) (dst : Nat) (val : BitVec 32)
    (pred : BitVec 3) (waitMask : BitVec 4) :
    (decodeRaw (encodeRaw (mkMovi op dst val pred waitMask))).imm32 = val := by
  rw [decodeRaw_encodeRaw]
  unfold mkMovi InstrWord.imm32
  bv_decide

/-- Divergence Partition Theorem 1: `then` (`EXEC & P`) and `else` (`EXEC & ~P`) are disjoint. -/
theorem divergence_disjoint (execMask p : BitVec 32) :
    (execMask &&& p) &&& (execMask &&& (~~~p)) = 0#32 := by
  bv_decide

/-- Divergence Partition Theorem 2: `then ∪ else` recovers the exact original `EXEC` mask (no lost lanes). -/
theorem divergence_complete (execMask p : BitVec 32) :
    (execMask &&& p) ||| (execMask &&& (~~~p)) = execMask := by
  bv_decide

/-- Predicated execution (`P1` and `!P1`) partitions `EXEC` cleanly. -/
theorem pred_p1_partition (execMask p1 p2 p3 allLanes : BitVec 32) :
    let mThen := computeActiveMask execMask p1 p2 p3 Pred.p1 allLanes
    let mElse := computeActiveMask execMask p1 p2 p3 Pred.notP1 allLanes
    (mThen &&& mElse = 0#32) ∧ (mThen ||| mElse = execMask) := by
  simp only [computeActiveMask, Pred.p1, Pred.notP1, Pred.exec, Pred.uniform]
  constructor <;> bv_decide

/-- `S_AND_SAVEEXEC` followed by `S_XOR_EXEC saved` switches cleanly to the `else` mask,
    and `S_OR_EXEC saved` restores the exact original `EXEC` mask! -/
theorem rdna_exec_if_else_restore (execOrig condMask : BitVec 32) :
    let saved    := execOrig
    let execThen := execOrig &&& condMask
    let execElse := execThen ^^^ saved
    let execRest := execElse ||| saved
    (execElse = execOrig &&& (~~~condMask)) ∧
    (execThen &&& execElse = 0#32) ∧
    (execThen ||| execElse = execOrig) ∧
    (execRest = execOrig) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> bv_decide

/-- `dp4aSpec` with zero `a` leaves accumulator unchanged. -/
theorem dp4aSpec_zero_a (b acc : BitVec 32) :
    dp4aSpec 0#32 b acc = acc := by
  unfold dp4aSpec
  bv_decide

/-- `dp4aSpec` is commutative in its two packed INT8 vectors `a` and `b`. -/
theorem dp4aSpec_comm (a b acc : BitVec 32) :
    dp4aSpec a b acc = dp4aSpec b a acc := by
  unfold dp4aSpec
  simp only [BitVec.mul_comm]

end LambdaGPU.Proofs
