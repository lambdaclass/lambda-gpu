import LambdaGPU

/-!
# Machine-Checked Axiom Audit & Proof Inventory (`LambdaGPU.Proofs.Audit`)

Prints the exact axioms depended on by every core theorem in `lambda-gpu`.
Every theorem MUST depend only on Lean's standard kernel axioms
(`[propext, Classical.choice, Quot.sound]`) with ZERO `sorryAx` and ZERO custom axioms!
-/

open LambdaGPU.Proofs
open LambdaGPU.Compiler

#print axioms decodeRaw_encodeRaw
#print axioms encodeRaw_decodeRaw
#print axioms mkMovi_imm32
#print axioms divergence_disjoint
#print axioms divergence_complete
#print axioms pred_p1_partition
#print axioms rdna_exec_if_else_restore
#print axioms dp4aSpec_comm
#print axioms sext8to32_eq
#print axioms sext16to32_eq
#print axioms dp4aSig_eq_spec
#print axioms activeMaskSig_eq_spec
#print axioms saluSig_eq_spec
#print axioms valuSig_eq_spec
#print axioms rrSelect4_work_conserving
#print axioms rrSelect4_grant_is_ready
#print axioms rrSelect4_bounded_wait_4
#print axioms tqueue_init_inv
#print axioms tqueue_push_inv
#print axioms tqueue_pop_inv
#print axioms tqueue_never_overflows
#print axioms barrier_wait_guarantees_drained
#print axioms async_commutes_when_disjoint
#print axioms fp32_bf16_roundtrip
#print axioms bf16MulSpec_zero_left
#print axioms bf16MulSpec_one_left
#print axioms bf16MulSig_eq_spec
#print axioms xyNextHop_decreases_dist
#print axioms xyNextHop_reaches_in_2_hops
#print axioms xyNextHop_no_y_to_x_turn
#print axioms compileGemm4x4_barrier_safe
#print axioms compileWarpSpecGemm_barrier_safe
#print axioms compileFusedAttention_barrier_safe
