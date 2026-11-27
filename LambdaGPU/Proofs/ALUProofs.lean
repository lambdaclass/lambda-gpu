import Std.Tactic.BVDecide
import LambdaHDL
import LambdaGPU.Spec.ISA
import LambdaGPU.HDL.ALU
import LambdaGPU.Proofs.BF16Proofs

/-!
# Machine-Checked `LambdaHDL` ALU Equivalence Proofs (`LambdaGPU.Proofs.ALUProofs`)

Proves that our pure `LambdaHDL.HExpr` ALU, DP4A, Scalar ALU, and Active Mask
expressions evaluate identically to the mathematical λISA-64 specifications —
AND automatically remain bit-exact after `LambdaHDL.HExpr.opt` via `LambdaHDL.Proofs.eval_opt`!
-/

namespace LambdaGPU.Proofs

open LambdaHDL
open LambdaGPU.ISA
open LambdaGPU.HDL

/-- `dp4aExpr` matches `dp4aSpec` for ALL environments and ALL 32-bit inputs. -/
theorem dp4aExpr_eval_eq_spec (env : HEnv) (a b acc : HExpr (.bv 32)) :
    (dp4aExpr a b acc).eval env = dp4aSpec (a.eval env) (b.eval env) (acc.eval env) := by
  rfl

/-- `saluExpr` matches `saluSpec` for ALL environments, opcodes, and 32-bit inputs. -/
theorem saluExpr_eval_eq_spec (env : HEnv)
    (opcode : HExpr (.bv 8)) (a b : HExpr (.bv 32)) :
    (saluExpr opcode a b).eval env = saluSpec (opcode.eval env) (a.eval env) (b.eval env) := by
  rfl

/-- `valuExpr` matches `valuSpec` for ALL environments, opcodes, and 32-bit inputs! -/
theorem valuExpr_eval_eq_spec (env : HEnv)
    (opcode : HExpr (.bv 8)) (a b c : HExpr (.bv 32)) :
    (valuExpr opcode a b c).eval env = valuSpec (opcode.eval env) (a.eval env) (b.eval env) (c.eval env) := by
  unfold valuExpr valuSpec
  simp only [HExpr.priorityMux, List.foldr, HExpr.eval,
    bf16Exp2Expr_eval_eq_spec, bf16RcpExpr_eval_eq_spec,
    bf16AddExpr_eval_eq_spec, bf16MulExpr_eval_eq_spec]
  rfl

/-- Optimized `valuExpr` (after `LambdaHDL.HExpr.opt`) STILL equals `valuSpec` unconditionally! -/
theorem valuExpr_opt_eq_spec (env : HEnv)
    (opcode : HExpr (.bv 8)) (a b c : HExpr (.bv 32)) :
    ((valuExpr opcode a b c).opt).eval env = valuSpec (opcode.eval env) (a.eval env) (b.eval env) (c.eval env) := by
  rw [LambdaHDL.Proofs.eval_opt, valuExpr_eval_eq_spec]

/-- **6-Stage Pipelined `EX0 → EX1` Scalar ALU Soundness**:
    Evaluating `saluFromMulExpr` with Stage-EX0's registered `a * b` equals `saluSpec`! -/
theorem saluFromMulExpr_eval_eq_spec (env : HEnv)
    (opcode : HExpr (.bv 8)) (a b : HExpr (.bv 32)) :
    (saluFromMulExpr opcode a b (a * b)).eval env = saluSpec (opcode.eval env) (a.eval env) (b.eval env) := rfl

/-- **6-Stage Pipelined `EX0 → EX1` Vector ALU Soundness (ALL 25 VALU + Softmax ML Opcodes)**:
    Evaluating `valuFromMulExpr` with Stage-EX0's registered products and shared `bf16AddSub`
    produces bit-for-bit identical results to `valuSpec` across ALL opcodes and 32-bit inputs! -/
theorem valuFromMulExpr_eval_eq_spec (env : HEnv)
    (opcode : HExpr (.bv 8)) (a b c : HExpr (.bv 32)) :
    let bfA := HExpr.bvSlice a 0 16
    let bfB := HExpr.bvSlice b 0 16
    let bfBSub := HExpr.mux (HExpr.bvEq opcode (.litBV Op.V_BF16_SUB)) (bfB ^^^ .litBV 0x8000#16) bfB
    (valuFromMulExpr opcode a b c (a * b) (dp4aDotExpr a b)
      (LambdaGPU.HDL.BF16.bf16Exp2Expr bfA)
      (LambdaGPU.HDL.BF16.bf16RcpExpr bfA)
      (LambdaGPU.HDL.BF16.bf16AddExpr bfA bfBSub)
      (LambdaGPU.HDL.BF16.bf16MulExpr bfA bfB)).eval env =
      valuSpec (opcode.eval env) (a.eval env) (b.eval env) (c.eval env) := by
  dsimp only
  unfold valuFromMulExpr valuSpec dp4aDotExpr dp4aSpec
  simp only [HExpr.priorityMux, List.foldr, HExpr.eval,
    bf16Exp2Expr_eval_eq_spec, bf16RcpExpr_eval_eq_spec,
    bf16AddExpr_eval_eq_spec, bf16MulExpr_eval_eq_spec]
  have hdp : ∀ (acc p0 p1 p2 p3 : BitVec 32), acc + (p0 + p1 + p2 + p3) = acc + p0 + p1 + p2 + p3 := by
    intro acc p0 p1 p2 p3; simp only [BitVec.add_assoc]
  rw [hdp]
  by_cases hsub : (opcode.eval env == Op.V_BF16_SUB) = true
  · have hne : (opcode.eval env == Op.V_BF16_ADD) = false := by
      have heq : opcode.eval env = Op.V_BF16_SUB := beq_iff_eq.mp hsub
      rw [heq]; decide
    simp only [hsub, hne, ↓reduceIte]
    rfl
  · have hf : (opcode.eval env == Op.V_BF16_SUB) = false := Bool.eq_false_iff.mpr hsub
    simp only [hf, Bool.false_eq_true, ↓reduceIte]
    rfl

private theorem activeMask_bv (e q1 q2 q3 : BitVec 4) (pr : BitVec 3) :
    BitVec.zeroExtend 32
      (if pr == Pred.exec then e
       else if pr == Pred.uniform then 0xF#4
       else if pr == Pred.p1 then e &&& q1
       else if pr == Pred.notP1 then e &&& ~~~q1
       else if pr == Pred.p2 then e &&& q2
       else if pr == Pred.notP2 then e &&& ~~~q2
       else if pr == Pred.p3 then e &&& q3
       else e &&& ~~~q3)
      = computeActiveMask
          (BitVec.zeroExtend 32 e)
          (BitVec.zeroExtend 32 q1)
          (BitVec.zeroExtend 32 q2)
          (BitVec.zeroExtend 32 q3)
          pr 0xF#32 &&& 0xF#32 := by
  unfold computeActiveMask Pred.exec Pred.uniform Pred.p1 Pred.notP1 Pred.p2 Pred.notP2 Pred.p3
  bv_decide

/-- `activeMaskExpr` matches 4-lane `computeActiveMask` for ALL masks and predicates. -/
theorem activeMaskExpr_eval_eq_spec (env : HEnv)
    (execMask p1 p2 p3 : HExpr (.bv 4)) (pred : HExpr (.bv 3)) :
    BitVec.zeroExtend 32 ((activeMaskExpr execMask p1 p2 p3 pred).eval env)
      = computeActiveMask
          (BitVec.zeroExtend 32 (execMask.eval env))
          (BitVec.zeroExtend 32 (p1.eval env))
          (BitVec.zeroExtend 32 (p2.eval env))
          (BitVec.zeroExtend 32 (p3.eval env))
          (pred.eval env)
          0xF#32 &&& 0xF#32 :=
  activeMask_bv (execMask.eval env) (p1.eval env) (p2.eval env) (p3.eval env) (pred.eval env)

end LambdaGPU.Proofs
