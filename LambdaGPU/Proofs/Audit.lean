import LambdaGPU

/-!
# Machine-Checked Axiom Audit & Proof Inventory (`LambdaGPU.Proofs.Audit`)

Prints the exact axioms depended on by every core theorem in `lambda-gpu` v2
(100% pure Lean 4 + `lambda-hdl` — ZERO Sparkle, ZERO `sorryAx`, ZERO custom axioms!).
-/

open LambdaGPU.Proofs
open LambdaGPU.Compiler

-- λISA-64 Codec & SIMT Divergence
#print axioms decodeRaw_encodeRaw
#print axioms encodeRaw_decodeRaw
#print axioms mkMovi_imm32
#print axioms divergence_disjoint
#print axioms divergence_complete
#print axioms pred_p1_partition
#print axioms rdna_exec_if_else_restore
#print axioms dp4aSpec_comm

-- LambdaHDL ALU & Optimizer Equivalence (Zero Sparkle!)
#print axioms dp4aExpr_eval_eq_spec
#print axioms saluExpr_eval_eq_spec
#print axioms saluFromMulExpr_eval_eq_spec
#print axioms valuExpr_eval_eq_spec
#print axioms valuFromMulExpr_eval_eq_spec
#print axioms valuExpr_opt_eq_spec
#print axioms activeMaskExpr_eval_eq_spec

-- LambdaHDL BFloat16 & Mixed-Precision BF16->FP32 Equivalence & Algebraic Laws
#print axioms fp32_bf16_roundtrip
#print axioms bf16_exact_mac_vectors
#print axioms bf16MulSpec_zero_left
#print axioms bf16MulSpec_one_left
#print axioms bf16MulExpr_eval_eq_spec
#print axioms bf16AddExpr_eval_eq_spec
#print axioms bf16MacExpr_opt_eq_spec
#print axioms bf16MulToFp32_hi16_eq_bf16Mul
#print axioms bf16MulToFp32Expr_eval_eq_spec
#print axioms fp32AddExpr_eval_eq_spec
#print axioms bf16MulFromProd_eq_bf16Mul
#print axioms bf16MulFromProdExpr_eval_eq_spec
#print axioms bf16Exp2Expr_eval_eq_spec
#print axioms bf16Exp2Spec_nonneg
#print axioms bf16Exp2_exact_vectors
#print axioms bf16RcpExpr_eval_eq_spec
#print axioms bf16Rcp_exact_vectors

-- Warp Scheduler, TQUEUE & SASS Barrier Invariants
#print axioms rrSelect4_work_conserving
#print axioms rrSelect4_grant_is_ready
#print axioms rrSelect4_bounded_wait_4
#print axioms tqueue_init_inv
#print axioms tqueue_push_inv
#print axioms tqueue_pop_inv
#print axioms tqueue_never_overflows
#print axioms barrier_wait_guarantees_drained
#print axioms async_commutes_when_disjoint

-- 2x2 Tile NoC XY-Routing Deadlock Freedom
#print axioms xyNextHop_decreases_dist
#print axioms xyNextHop_reaches_in_2_hops
#print axioms xyNextHop_no_y_to_x_turn

-- Verified TileDSL Compiler Barrier Safety & Golden Small-Step Operational Semantics
#print axioms compileGemm4x4_barrier_safe
#print axioms compileWarpSpecGemm_barrier_safe
#print axioms compileFusedAttention_barrier_safe
#print axioms stepWarp_s_movi
#print axioms stepWarp_t_clear
#print axioms stepWarp_dma_push
#print axioms stepWarp_w_mma_i8
#print axioms stepWarp_w_mma_bf16
#print axioms stepWarp_w_mma_bf16_f32
#print axioms stepWarp_t_mov
#print axioms stepWarp_stg
#print axioms stepWarp_s_end
#print axioms compileGemm4x4_end_to_end_spec
