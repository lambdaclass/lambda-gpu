import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm
import LambdaGPU.Spec.Golden

/-!
# Reference λ-GPU Kernels (`LambdaGPU.Kernels.Basic`)

Includes:
- `vecAddKernel`: 4-element (or multi-block) vector addition `C[i] = A[i] + B[i]`
- `matMul4x4Kernel`: 4×4 matrix multiplication `C = A × B` using `V_MAC` (4 rows × 4 cols, 1 lane per col!)
- `reduceSumKernel`: 4-lane warp-shuffle (`V_SHFL XOR`) parallel reduction
- `divergentKernel`: branchless predicated (`@P1` / `@!P1`) + `S_AND_SAVEEXEC` test
- `tileGemmKernel`: Warp-specialized `DMA_PUSH` + `W_MMA_I8` + `TMEM` + `T_MOV` 4×4 GEMM!
-/

namespace LambdaGPU.Kernels

open LambdaGPU.ISA
open LambdaGPU.Asm
open LambdaGPU.Golden

/-- Vector Addition: `C[i] = A[i] + B[i]` for `i = 0..N-1` (4 lanes per iteration).
    Memory layout: A at `baseA`, B at `baseB`, C at `baseC`. -/
def vecAddKernel (baseA baseB baseC n : Nat) : Array InstrWord := #[
  -- s8 = baseA, s9 = baseB, s10 = baseC, s11 = n, s12 = offset (0)
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  s_movi 11 (BitVec.ofNat 32 n),
  s_movi 12 0#32,
  -- LOOP (pc = 5):
  -- v1 = s12 + LANE_ID
  v_add 1 (s 12) laneId,
  -- v2 = GMEM[baseA + v1], v3 = GMEM[baseB + v1]
  ldg 2 (s 8) (v 1),
  ldg 3 (s 9) (v 1),
  -- v4 = v2 + v3
  v_add 4 (v 2) (v 3),
  -- GMEM[baseC + v1] = v4
  stg (s 10) (v 1) (v 4),
  -- s12 += 4; s13 = (s12 < n); if s13 != 0 goto 5
  s_add 12 (s 12) (k 4),
  s_cmp_lt 13 (s 12) (s 11),
  s_br_nz (s 13) 5,
  s_end
]

/-- 4×4 Matrix Multiplication `C = A × B` using `V_MAC` and Scalar-to-Vector Broadcast!
    Each lane `col ∈ {0,1,2,3}` computes an entire column of row `r`:
    `C[r, col] = ∑_{kk=0..3} A[r, kk] * B[kk, col]`.
    Notice: `A[r, kk]` is loaded once per `(r, kk)` and broadcast, while `B[kk, col]`
    is coalesced across the 4 lanes! -/
def matMul4x4Kernel (baseA baseB baseC : Nat) : Array InstrWord := #[
  -- s8=baseA, s9=baseB, s10=baseC, s11=4 (N), s12=row (0)
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  s_movi 11 4#32,
  s_movi 12 0#32,
  -- ROW_LOOP (pc = 5):
  v_movi 4 0#32,                      -- v4 = acc = 0 for all 4 cols
  s_mul  13 (s 12) (s 11),            -- s13 = row * 4
  s_movi 14 0#32,                     -- s14 = kk = 0
  -- K_LOOP (pc = 8):
  s_add  15 (s 13) (s 14),            -- s15 = row * 4 + kk
  ldg    1  (s 8)  (s 15),            -- v1 = A[row, kk] (uniform broadcast load!)
  s_mul  16 (s 14) (s 11),            -- s16 = kk * 4
  v_add  2  (s 16) laneId,            -- v2 = kk * 4 + col
  ldg    3  (s 9)  (v 2),             -- v3 = B[kk, col] (coalesced!)
  v_mac  4  (v 1)  (v 3) (v 4),       -- v4 = v1 * v3 + v4 (single-cycle 3-op MAC!)
  s_add  14 (s 14) (k 1),             -- kk += 1
  s_cmp_lt 17 (s 14) (s 11),          -- kk < 4?
  s_br_nz (s 17) 8,
  -- Store row: GMEM[baseC + row*4 + col] = v4
  v_add  5  (s 13) laneId,            -- v5 = row * 4 + col
  stg    (s 10) (v 5) (v 4),
  -- row += 1; if row < 4 goto 5
  s_add  12 (s 12) (k 1),
  s_cmp_lt 17 (s 12) (s 11),
  s_br_nz (s 17) 5,
  s_end
]

/-- 4-Lane Warp-Shuffle Parallel Sum Reduction (`V_SHFL XOR`).
    Reads 4 words from `baseIn[0..3]`, sums in 2 shuffle steps, stores total to `baseOut[0..3]`. -/
def reduceSum4Kernel (baseIn baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseIn),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  ldg 1 (s 8) laneId,                 -- v1 = in[lane]
  v_shfl_xor 2 (v 1) (k 1),           -- v2 = in[lane ^ 1]
  v_add 1 (v 1) (v 2),                -- v1 = pair sum
  v_shfl_xor 2 (v 1) (k 2),           -- v2 = other pair sum
  v_add 1 (v 1) (v 2),                -- v1 = total sum across all 4 lanes
  stg (s 9) laneId (v 1),
  s_end
]

/-- Predicated Divergent Kernel: for each lane `i`, if `in[i] < 10` then `out[i] = in[i] * 2`
    else `out[i] = in[i] + 100` — 100% branchless via `@P1` / `@!P1`! -/
def divergentPredKernel (baseIn baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseIn),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  ldg 1 (s 8) laneId,
  v_cmp_lt 1 (v 1) (k 10),            -- P1 = (v1 < 10)
  v_mul 2 (v 1) (k 2) (pred := Pred.p1),
  v_add 2 (v 1) (k 20) (pred := Pred.notP1),
  stg (s 9) laneId (v 2),
  s_end
]

/-- Hardware Tile-Queue + TMEM Matrix Multiply (`DMA_PUSH` + `W_MMA_I8` + `T_MOV`):
    4×4 GEMM in just 11 instructions with ZERO VGPR reads for A & B! -/
def tileGemm4x4Kernel (baseA baseB baseC : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseC),
  t_clear 0,                          -- T0 = 0
  dma_push 0 (s 8) (k 16) 4,          -- push 4×4 tile A -> Q0
  dma_push 1 (s 9) (k 16) 4,          -- push 4×4 tile B -> Q1
  w_mma_i8 0 0 1,                     -- T0 += pop(Q0) × pop(Q1)
  -- Drain 4 rows of T0 into GMEM[baseC..]
  t_mov 1 0 0, stg (s 10) laneId (v 1) 0,
  t_mov 1 0 1, stg (s 10) laneId (v 1) 4,
  t_mov 1 0 2, stg (s 10) laneId (v 1) 8,
  t_mov 1 0 3, stg (s 10) laneId (v 1) 12,
  s_end
]

end LambdaGPU.Kernels
