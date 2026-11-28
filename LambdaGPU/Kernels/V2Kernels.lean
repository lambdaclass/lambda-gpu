import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm

/-!
# λ-GPU v2 Advanced Kernels (`LambdaGPU.Kernels.V2Kernels`)

New v2 showcase kernels exercising every Wave-5 hardware feature:
1. **`bf16Gemm4x4Kernel`**: Native **`W_MMA_BF16`** 4×4 BFloat16 GEMM (verified bit-exact
   against `LambdaGPU.HDL.BF16.bf16MacSpec`!).
2. **`latencyHidingComputeKernel`**: Multi-warp (`1` vs `4` warps) streaming `LDG` + ALU + `STG`
   over 16 elements per warp — directly measures **SIMT Latency Hiding** under `DRAM_LATENCY = 50`!
3. **`singleWarpTiledGemmKernel`**: Single-warp K-tiled GEMM baseline (`kTiles` tiles) for
   direct apples-to-apples ablation against **2-Warp Warp-Specialized Double-Buffered GEMM**
   under `DRAM_LATENCY = 50`!
4. **`meshNoCAttentionCore0/1/2/3`**: True **2×2 Multi-Core Hardware Tile-NoC Fused Attention**
   (`Core 0` computes `S = Q × Kᵀ` and executes `TILE_SEND` → `Core 1` receives `S` directly into
   `Q0` with **0 DRAM bytes**, scales `P = S × Scale` via `W_MMA_I8`, and `TILE_SEND`s `P` →
   `Core 2` receives `P` directly into `Q0`, streams `V` into `Q1`, computes `O = P × V`, and
   writes final `O` to DRAM — **0 DRAM bytes spilled for intermediates `S` and `P`!**).
-/

namespace LambdaGPU.Kernels

open LambdaGPU.ISA
open LambdaGPU.Asm

/-- Native BFloat16 4×4 Matrix Multiply (`W_MMA_BF16` + `DMA_PUSH` + `TMEM` + `T_MOV`):
    Computes `C = A × B` in IEEE BFloat16 (stored in low 16 bits of each 32-bit word). -/
def bf16Gemm4x4Kernel (baseA baseB baseC : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  t_clear 0,
  dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
  dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
  w_mma_bf16 0 0 1 (waitMask := 0#4) (bar := 1#2),
  t_mov 1 0 0 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 12,
  s_end
]

/-- **Mixed-Precision `BF16 × BF16 → FP32` 4×4 Tensor Core GEMM (`W_MMA_BF16_F32`)**:
    H100 / TPU-style lossless BF16 widening multiply + full 23-bit mantissa IEEE-754 FP32
    accumulation directly in `TMEM[0]`, sharing the 4-wide BF16 multiplier array at zero extra DSPs! -/
def bf16F32Gemm4x4Kernel (baseA baseB baseC : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  t_clear 0,
  dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
  dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
  w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2),
  t_mov 1 0 0 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 12,
  s_end
]

/-- Latency-Hiding Multi-Warp Vector Benchmark (`out[i] = (A[i] * 3 + B[i]) + 1`):
    Each warp `w` processes `itersPerWarp` chunks of 4 words (`total = nWarps * itersPerWarp * 4`).
    Run with `warp_enable_mask = 0x1` (1 warp, `iters=4`) vs `warp_enable_mask = 0xF` (4 warps, `iters=1`)
    doing the EXACT same 16-word workload under `DRAM_LATENCY = 50` cycles to measure real SIMT latency hiding! -/
def latencyHidingKernel (baseA baseB baseC itersPerWarp : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  s_movi 11 (BitVec.ofNat 32 itersPerWarp),
  s_mul  12 (s SReg.warpId) (s 11),      -- s12 = warpId * itersPerWarp
  s_mul  12 (s 12) (k 4),                -- s12 = start word offset
  s_movi 13 0#32,                        -- s13 = iter = 0
  -- LOOP (PC 7):
  v_add  1  (s 12) laneId,               -- v1 = offset + laneId
  ldg    2  (s 8)  (v 1),                -- v2 = A[v1] (50-cycle DRAM!)
  ldg    3  (s 9)  (v 1),                -- v3 = B[v1] (50-cycle DRAM!)
  v_mac  4  (v 2)  (k 3) (v 3),          -- v4 = A*3 + B
  v_add  4  (v 4)  (k 1),                -- v4 = A*3 + B + 1
  stg    (s 10) (v 1) (v 4),             -- C[v1] = v4
  s_add  12 (s 12) (k 4),
  s_add  13 (s 13) (k 1),
  s_cmp_lt 14 (s 13) (s 11),
  s_br_nz (s 14) 7,
  s_end
]

/-- Single-Warp K-Tiled GEMM baseline (`C[4×4] = ∑_{t=0..kTiles-1} A_t × B_t`):
    Used as direct apples-to-apples baseline against 2-warp Warp-Specialized Double-Buffered GEMM
    under `DRAM_LATENCY = 50` cycles! -/
def singleWarpTiledGemmKernel (baseA baseB baseC kTiles strideA strideB : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  s_movi 11 (BitVec.ofNat 32 kTiles),
  s_movi 12 0#32,
  s_movi 13 (BitVec.ofNat 32 (4 * strideB)),
  t_clear 0,
  -- LOOP (PC 7):
  dma_push 0 (s 8) (k 16) strideA (bar := 0#2),
  dma_push 1 (s 9) (k 16) strideB (bar := 0#2),
  w_mma_i8 0 0 1 (waitMask := 0#4) (bar := 1#2),
  s_add 8  (s 8)  (k 4),
  s_add 9  (s 9)  (s 13),
  s_add 12 (s 12) (k 1),
  s_cmp_lt 14 (s 12) (s 11),
  s_br_nz (s 14) 7,
  t_mov 1 0 0 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), stg (s 10) laneId (v 1) 12,
  s_end
]

/-- **2×2 Mesh Core 0 (Zero-DRAM-Spill Fused Attention Stage 1)**:
    Reads `Q` and `Kᵀ` from DRAM, computes `S = Q × Kᵀ` in `TMEM[0]`, and streams `S`
    DIRECTLY over the 128-bit Hardware Tile NoC (`TILE_SEND`) into **Core 1's `Q0`**
    with **0 DRAM bytes written for `S`**! -/
def meshNoCAttnCore0 (baseQ baseKT : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseQ),
  s_movi 9 (BitVec.ofNat 32 baseKT),
  t_clear 0,
  dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
  dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
  w_mma_i8 0 0 1 (waitMask := 0#4) (bar := 1#2),
  tile_send 1 0 0 (waitMask := 0x2#4),     -- stream S straight into Core 1 Q0 (0 DRAM bytes!)
  s_end
]

/-- **2×2 Mesh Core 1 (Zero-DRAM-Spill Fused Attention Stage 2)**:
    Receives `S` directly off the Hardware Tile NoC into `Q0` (NO `DMA_PUSH` for `S`!),
    loads `V` into `Q1` from DRAM, computes `O = S × V` via `W_MMA_I8`, and streams `O`
    over the Hardware Tile NoC (`TILE_SEND`) into **Core 2's `Q0`**! -/
def meshNoCAttnCore1 (baseV : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseV),
  t_clear 0,
  dma_push 1 (s 8) (k 16) 4 (bar := 0#2),  -- only V comes from DRAM; S arrives via Tile NoC into Q0!
  w_mma_i8 0 0 1 (waitMask := 0#4) (bar := 1#2),
  tile_send 2 0 0 (waitMask := 0x2#4),     -- stream O = (Q×Kᵀ)×V straight into Core 2 Q0!
  s_end
]

/-- **2×2 Mesh Core 2 (Zero-DRAM-Spill Fused Attention Stage 3 / Final Projection)**:
    Receives `O` directly off the Hardware Tile NoC into `Q0`, loads output projection `W_O`
    into `Q1`, computes final `Y = O × W_O = ((Q × Kᵀ) × V) × W_O` via `W_MMA_I8`, and
    writes ONLY the final result `Y` to DRAM! (Zero DRAM spill for BOTH `S` and `O`!) -/
def meshNoCAttnCore2 (baseWO baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseWO),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  t_clear 0,
  dma_push 1 (s 8) (k 16) 4 (bar := 0#2),  -- only W_O from DRAM; O arrives via Tile NoC into Q0!
  w_mma_i8 0 0 1 (waitMask := 0#4) (bar := 1#2),
  t_mov 1 0 0 (waitMask := 0x2#4), stg (s 9) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), stg (s 9) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), stg (s 9) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), stg (s 9) laneId (v 1) 12,
  s_end
]

/-- **Native BFloat16 Fused FlashAttention Tile (`O = ReLU_BF16(Q × Kᵀ) × V`)**:
    100% native BFloat16 end-to-end:
    Stage 1: `S = Q × Kᵀ` via 2-stage pipelined `W_MMA_BF16` into `TMEM[0]`
    Stage 2: Per-row SIMT `V_BF16_RELU` activation directly out of `TMEM` (clamps negative BF16 scores to `0.0`)
    Stage 3: `O = P × V` via 2-stage pipelined `W_MMA_BF16` into `TMEM[0]` -> store `O`! -/
def bf16FusedAttn4x4Kernel (baseQ baseKT baseV baseTmpP baseOut : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseQ),
  s_movi 9  (BitVec.ofNat 32 baseKT),
  s_movi 10 (BitVec.ofNat 32 baseTmpP),
  t_clear 0,
  dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
  dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
  w_mma_bf16 0 0 1 (waitMask := 0#4) (bar := 1#2),
  t_mov 1 0 0 (waitMask := 0x2#4), { pred := Pred.exec, opcode := Op.V_BF16_RELU, dst := 1#7, src0 := v 1 }, stg (s 10) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), { pred := Pred.exec, opcode := Op.V_BF16_RELU, dst := 1#7, src0 := v 1 }, stg (s 10) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), { pred := Pred.exec, opcode := Op.V_BF16_RELU, dst := 1#7, src0 := v 1 }, stg (s 10) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), { pred := Pred.exec, opcode := Op.V_BF16_RELU, dst := 1#7, src0 := v 1 }, stg (s 10) laneId (v 1) 12,
  s_movi 11 (BitVec.ofNat 32 baseV),
  s_movi 12 (BitVec.ofNat 32 baseOut),
  t_clear 0,
  dma_push 0 (s 10) (k 16) 4 (bar := 0#2),
  dma_push 1 (s 11) (k 16) 4 (bar := 0#2),
  w_mma_bf16 0 0 1 (waitMask := 0#4) (bar := 1#2),
  t_mov 1 0 0 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 0,
  t_mov 1 0 1 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 4,
  t_mov 1 0 2 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 8,
  t_mov 1 0 3 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 12,
  s_end
]

/-- **True Mixed-Precision Online-Softmax FlashAttention-2 (`O_fp32 = Softmax2(Q_bf16 × Kᵀ_bf16) × V_bf16`)**:
    100% hardware-executed end-to-end on λ-GPU v2.4:
    1. **Stage 1 (`W_MMA_BF16_F32`)**: Computes 4×4 attention scores `S = Q × Kᵀ` in full IEEE FP32 in `TMEM[0]`.
    2. **Stage 2 (Warp-Parallel Numerically-Stable Softmax)**: For each row `r ∈ 0..3`:
       - Drains FP32 row `S[r, 0..3]` via `T_MOV` and casts to BF16 (`V_FP32_TO_BF16`)
       - Computes row maximum `m_r = max_j S[r, j]` via 2-step `V_SHFL XOR` + `V_BF16_MAX`
       - Shifts & exponentiates `e_j = 2^(S[r, j] - m_r)` via `V_BF16_SUB` + zero-DSP `V_BF16_EXP2`
       - Computes row sum `l_r = ∑_j e_j` via 2-step `V_SHFL XOR` + `V_BF16_ADD`
       - Normalizes `P[r, j] = e_j * (1 / l_r)` via zero-DSP `V_BF16_RCP` + shared-DSP `V_BF16_MUL`
       - Stores normalized probability row `P[r, 0..3]` to `tmpP`.
    3. **Stage 3 (`W_MMA_BF16_F32`)**: Computes final attention output `O = P × V` in full IEEE FP32! -/
def flashSoftmaxAttn4x4Kernel (baseQ baseKT baseV baseTmpP baseOut : Nat) : Array InstrWord :=
  let softmaxRow (r : Nat) : Array InstrWord := #[
    t_mov 1 0 r (waitMask := 0x2#4),           -- v1 = S_fp32[r, lane]
    v_fp32_to_bf16 1 (v 1),                    -- v1 = S_bf16[r, lane]
    v_shfl_xor 2 (v 1) (k 1),                  -- butterfly max step 1
    v_bf16_max 3 (v 1) (v 2),
    v_shfl_xor 2 (v 3) (k 2),                  -- butterfly max step 2 -> v3 = m_r
    v_bf16_max 3 (v 3) (v 2),
    v_bf16_sub 4 (v 1) (v 3),                  -- v4 = S[r, lane] - m_r <= 0
    v_bf16_exp2 4 (v 4),                       -- v4 = 2^(S - m_r) in (0, 1]
    v_shfl_xor 2 (v 4) (k 1),                  -- butterfly sum step 1
    v_bf16_add 5 (v 4) (v 2),
    v_shfl_xor 2 (v 5) (k 2),                  -- butterfly sum step 2 -> v5 = l_r
    v_bf16_add 5 (v 5) (v 2),
    v_bf16_rcp 5 (v 5),                        -- v5 = 1 / l_r
    v_bf16_mul 4 (v 4) (v 5),                  -- v4 = P[r, lane] = e / l_r
    stg (s 10) laneId (v 4) (Int.ofNat (r * 4))
  ]
  #[
    s_movi 8  (BitVec.ofNat 32 baseQ),
    s_movi 9  (BitVec.ofNat 32 baseKT),
    s_movi 10 (BitVec.ofNat 32 baseTmpP),
    t_clear 0,
    dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2)
  ] ++ softmaxRow 0 ++ softmaxRow 1 ++ softmaxRow 2 ++ softmaxRow 3 ++ #[
    s_movi 11 (BitVec.ofNat 32 baseV),
    s_movi 12 (BitVec.ofNat 32 baseOut),
    t_clear 0,
    dma_push 0 (s 10) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 11) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2),
    t_mov 1 0 0 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 0,
    t_mov 1 0 1 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 4,
    t_mov 1 0 2 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 8,
    t_mov 1 0 3 (waitMask := 0x2#4), stg (s 12) laneId (v 1) 12,
    s_end
  ]

/-- **True Multi-Block Online-Rescaling FlashAttention-2 (`O = Softmax2(Q × [K0ᵀ | K1ᵀ]) × [V0; V1]`)**:
    Streams **2 K/V blocks ($N=8$)** in a single online pass WITHOUT ever materializing the $4 \times 8$
    score matrix $S$:
    - **Block 0 (`K0ᵀ`, `V0`)**: computes `S0 = Q × K0ᵀ` (`W_MMA_BF16_F32`), per-row max `m0` → `SMEM[0..3]`,
      unnormalized `P̃0 = 2^(S0 - m0)`, row sum `l0` → `SMEM[4..7]`, `O0 = P̃0 × V0` (`W_MMA_BF16_F32`) → `SMEM[16..31]`.
    - **Block 1 (`K1ᵀ`, `V1`)**: computes `S1 = Q × K1ᵀ` (`W_MMA_BF16_F32`), updates running
      `m_new = max(m0, m1)`, rescale factor `α = 2^(m0 - m_new)` → `SMEM[8..11]`, unnormalized
      `P̃1 = 2^(S1 - m_new)`, running normalizer `l_new = α * l0 + sum(P̃1)` → `SMEM[4..7]`,
      `O1 = P̃1 × V1` (`W_MMA_BF16_F32`), then merges & normalizes `O_final = (α * O0 + O1) / l_new`! -/
def flashOnlineAttn4x8Kernel (baseQ baseK0T baseK1T baseV0 baseV1 baseTmpP baseOut : Nat) : Array InstrWord :=
  let blk0Row (r : Nat) : Array InstrWord := #[
    t_mov 1 0 r (waitMask := 0x2#4),              -- v1 = S0_fp32[r, lane]
    v_fp32_to_bf16 1 (v 1),                       -- v1 = S0_bf16[r, lane]
    v_shfl_xor 2 (v 1) (k 1),
    v_bf16_max 3 (v 1) (v 2),
    v_shfl_xor 2 (v 3) (k 2),
    v_bf16_max 3 (v 3) (v 2),                     -- v3 = m0[r]
    sts (k 0) (k 0) (v 3) (Int.ofNat r),          -- SMEM[r] = m0[r]
    v_bf16_sub 4 (v 1) (v 3),                     -- v4 = S0 - m0 <= 0
    v_bf16_exp2 4 (v 4),                          -- v4 = P̃0[r, lane]
    v_shfl_xor 2 (v 4) (k 1),
    v_bf16_add 5 (v 4) (v 2),
    v_shfl_xor 2 (v 5) (k 2),
    v_bf16_add 5 (v 5) (v 2),                     -- v5 = l0[r]
    sts (k 0) (k 0) (v 5) (Int.ofNat (4 + r)),    -- SMEM[4+r] = l0[r]
    stg (s 10) laneId (v 4) (Int.ofNat (r * 4))   -- tmpP[r*4+lane] = P̃0
  ]
  let saveO0Row (r : Nat) : Array InstrWord := #[
    t_mov 1 0 r (waitMask := 0x2#4),
    v_fp32_to_bf16 1 (v 1),
    sts (k 16) laneId (v 1) (Int.ofNat (r * 4))   -- SMEM[16+r*4+lane] = O0_bf16
  ]
  let blk1Row (r : Nat) : Array InstrWord := #[
    t_mov 1 0 r (waitMask := 0x2#4),              -- v1 = S1_fp32[r, lane]
    v_fp32_to_bf16 1 (v 1),                       -- v1 = S1_bf16[r, lane]
    v_shfl_xor 2 (v 1) (k 1),
    v_bf16_max 3 (v 1) (v 2),
    v_shfl_xor 2 (v 3) (k 2),
    v_bf16_max 3 (v 3) (v 2),                     -- v3 = m_blk1
    lds 6 (k 0) (k 0) (Int.ofNat r),              -- v6 = m_old = m0[r]
    v_bf16_max 7 (v 6) (v 3),                     -- v7 = m_new = max(m_old, m_blk1)
    v_bf16_sub 8 (v 6) (v 7),                     -- v8 = m_old - m_new <= 0
    v_bf16_exp2 8 (v 8),                          -- v8 = alpha = 2^(m_old - m_new)
    sts (k 0) (k 0) (v 8) (Int.ofNat (8 + r)),    -- SMEM[8+r] = alpha
    v_bf16_sub 4 (v 1) (v 7),                     -- v4 = S1 - m_new <= 0
    v_bf16_exp2 4 (v 4),                          -- v4 = P̃1[r, lane]
    v_shfl_xor 2 (v 4) (k 1),
    v_bf16_add 5 (v 4) (v 2),
    v_shfl_xor 2 (v 5) (k 2),
    v_bf16_add 5 (v 5) (v 2),                     -- v5 = l_blk1
    lds 9 (k 0) (k 0) (Int.ofNat (4 + r)),        -- v9 = l_old
    v_bf16_mul 9 (v 9) (v 8),                     -- v9 = l_old * alpha
    v_bf16_add 9 (v 9) (v 5),                     -- v9 = l_new = l_old * alpha + l_blk1
    sts (k 0) (k 0) (v 9) (Int.ofNat (4 + r)),    -- SMEM[4+r] = l_new
    stg (s 10) laneId (v 4) (Int.ofNat (r * 4))   -- tmpP[r*4+lane] = P̃1
  ]
  let finalMergeRow (r : Nat) : Array InstrWord := #[
    t_mov 1 0 r (waitMask := 0x2#4),              -- v1 = O1_fp32
    v_fp32_to_bf16 1 (v 1),                       -- v1 = O1_bf16
    lds 2 (k 16) laneId (Int.ofNat (r * 4)),      -- v2 = O0_bf16
    lds 8 (k 0) (k 0) (Int.ofNat (8 + r)),        -- v8 = alpha
    lds 9 (k 0) (k 0) (Int.ofNat (4 + r)),        -- v9 = l_final
    v_bf16_mul 2 (v 2) (v 8),                     -- v2 = alpha * O0
    v_bf16_add 1 (v 2) (v 1),                     -- v1 = alpha * O0 + O1
    v_bf16_rcp 9 (v 9),                           -- v9 = 1 / l_final
    v_bf16_mul 1 (v 1) (v 9),                     -- v1 = (alpha * O0 + O1) / l_final
    v_bf16_to_fp32 1 (v 1),                       -- v1 = O_final_fp32
    stg (s 12) laneId (v 1) (Int.ofNat (r * 4))
  ]
  -- Block 0: S0 = Q * K0^T -> (m0, l0, P̃0) -> O0 = P̃0 * V0
  #[
    s_movi 8  (BitVec.ofNat 32 baseQ),
    s_movi 9  (BitVec.ofNat 32 baseK0T),
    s_movi 10 (BitVec.ofNat 32 baseTmpP),
    t_clear 0,
    dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2)
  ] ++ blk0Row 0 ++ blk0Row 1 ++ blk0Row 2 ++ blk0Row 3 ++ #[
    s_movi 11 (BitVec.ofNat 32 baseV0),
    t_clear 0,
    dma_push 0 (s 10) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 11) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2)
  ] ++ saveO0Row 0 ++ saveO0Row 1 ++ saveO0Row 2 ++ saveO0Row 3 ++ #[
    -- Block 1: S1 = Q * K1^T -> online rescale (m_new, alpha, l_new, P̃1) -> O1 = P̃1 * V1 -> merge
    s_movi 9  (BitVec.ofNat 32 baseK1T),
    t_clear 0,
    dma_push 0 (s 8) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 9) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2)
  ] ++ blk1Row 0 ++ blk1Row 1 ++ blk1Row 2 ++ blk1Row 3 ++ #[
    s_movi 11 (BitVec.ofNat 32 baseV1),
    s_movi 12 (BitVec.ofNat 32 baseOut),
    t_clear 0,
    dma_push 0 (s 10) (k 16) 4 (bar := 0#2),
    dma_push 1 (s 11) (k 16) 4 (bar := 0#2),
    w_mma_bf16_f32 0 0 1 (waitMask := 0#4) (bar := 1#2)
  ] ++ finalMergeRow 0 ++ finalMergeRow 1 ++ finalMergeRow 2 ++ finalMergeRow 3 ++ #[
    s_end
  ]

/-- **2×2 Mesh Core 3 (Parallel BF16 GEMM Head)**: -/
def meshNoCCore3BF16 (baseA baseB baseC : Nat) : Array InstrWord :=
  bf16Gemm4x4Kernel baseA baseB baseC

/-- **2×2 Mesh Core 3 (Concurrent Mixed-Precision Online-Softmax FlashAttention-2 Head)**:
    Runs full `W_MMA_BF16_F32` + warp-parallel Softmax (`V_BF16_EXP2`/`V_BF16_RCP`/`V_BF16_MUL`)
    concurrently alongside Cores 0–2's zero-DRAM-spill Tile-NoC Attention pipeline! -/
def meshNoCCore3FlashAttn (baseQ baseKT baseV baseTmpP baseOut : Nat) : Array InstrWord :=
  flashSoftmaxAttn4x4Kernel baseQ baseKT baseV baseTmpP baseOut

end LambdaGPU.Kernels
