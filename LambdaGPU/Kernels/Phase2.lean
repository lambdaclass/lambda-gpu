import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm

/-!
# Phase 2 Advanced SIMT Kernels (`LambdaGPU.Kernels.Phase2`)

Stress-tests every Phase 2 hardware feature:
1. `execDivergenceKernel`: True RDNA-style `EXEC` divergence (`S_AND_SAVEEXEC` + `S_XOR_EXEC` + `S_OR_EXEC`)
2. `dp4aKernel`: Packed 4×INT8 signed dot-product accumulate (`V_DP4A`) across 4 lanes
3. `multiWarpSharedBarKernel`: 4 Warps × 4 Lanes (= 16 threads) exchanging data through
   banked Shared Scratchpad SRAM (`STS` → `S_BAR` → `LDS`) and storing to `GMEM`
4. `bankConflictKernel`: Deliberate same-bank scatter/gather exercising the coalescer's
   automatic conflict-serialization fallback!
-/

namespace LambdaGPU.Kernels

open LambdaGPU.ISA
open LambdaGPU.Asm

/-- True `EXEC` mask divergence (`S_AND_SAVEEXEC` / `S_XOR_EXEC` / `S_OR_EXEC`):
    Lanes 0,1 (mask `0b0011`) compute `in[i] * 10 + 1`;
    Lanes 2,3 (mask `0b1100`) compute `in[i] + 50`;
    Then `EXEC` is restored to `0b1111` and all 4 lanes store `out[i]`. -/
def execDivergenceKernel (baseIn baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseIn),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  ldg 1 (s 8) laneId,                  -- v1 = in[lane]
  s_movi 10 0x3#32,                    -- mask = 0b0011 (lanes 0, 1)
  s_and_saveexec 11 (s 10),            -- s11 = saved EXEC (0xF); EXEC = 0b0011
  v_mac 2 (v 1) (k 10) (k 1),          -- THEN (lanes 0,1): v2 = v1 * 10 + 1
  s_xor_exec (s 11),                   -- EXEC = 0b0011 ^ 0b1111 = 0b1100 (lanes 2,3)
  v_add 2 (v 1) (k 20),                -- ELSE (lanes 2,3): v2 = v1 + 20
  v_add 2 (v 2) (k 30),                -- ELSE (lanes 2,3): v2 = v1 + 50
  s_or_exec (s 11),                    -- RESTORE EXEC = 0b1111
  stg (s 9) laneId (v 2),              -- all 4 lanes store v2
  s_end
]

/-- Packed 4×INT8 signed dot product (`V_DP4A`):
    Loads 4 packed INT8×4 pairs from `baseA[0..3]` and `baseB[0..3]`,
    computes `acc + dot4_i8(A[i], B[i])` with `acc = 100`, stores to `baseOut[0..3]`. -/
def dp4aKernel (baseA baseB baseOut : Nat) : Array InstrWord := #[
  s_movi 8  (BitVec.ofNat 32 baseA),
  s_movi 9  (BitVec.ofNat 32 baseB),
  s_movi 10 (BitVec.ofNat 32 baseOut),
  ldg 1 (s 8) laneId,
  ldg 2 (s 9) laneId,
  v_movi 3 100#32,
  v_dp4a 4 (v 1) (v 2) (v 3),
  stg (s 10) laneId (v 4),
  s_end
]

/-- 4-Warp × 4-Lane (= 16 threads) Shared Memory + Block Barrier (`S_BAR`) kernel!
    - Each thread computes `tid = WARP_ID * 4 + LANE_ID` (`0..15`)
    - Loads `in[tid]`, writes `in[tid] + 1` into `SMEM[tid]` (`STS`)
    - Synchronizes ALL 4 warps via `S_BAR`
    - Reads reversed neighbor `SMEM[15 - tid]` (`LDS`) and stores to `out[tid]`! -/
def multiWarpSharedBarKernel (baseIn baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseIn),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  s_mul 10 (s SReg.warpId) (k 4),      -- s10 = warpId * 4
  v_add 1 (s 10) laneId,               -- v1 = tid (0..15)
  ldg 2 (s 8) (v 1),                   -- v2 = in[tid]
  v_add 3 (v 2) (k 1),                 -- v3 = in[tid] + 1
  sts (k 0) (v 1) (v 3),               -- SMEM[tid] = v3
  s_bar,                               -- wait for all 4 warps!
  v_sub 4 (k 15) (v 1),                -- v4 = 15 - tid
  lds 5 (k 0) (v 4),                   -- v5 = SMEM[15 - tid]
  stg (s 9) (v 1) (v 5),               -- out[tid] = v5
  s_end
]

/-- Deliberate 4-way Bank Conflict kernel:
    Lane `l` accesses address `base + l * 4` (ALL 4 lanes hit Bank 0!).
    Exercises automatic conflict serialization on both `LDG` and `STG`. -/
def bankConflictKernel (baseIn baseOut : Nat) : Array InstrWord := #[
  s_movi 8 (BitVec.ofNat 32 baseIn),
  s_movi 9 (BitVec.ofNat 32 baseOut),
  v_mul 1 laneId (k 4),                -- v1 = 0, 4, 8, 12 (all Bank 0!)
  ldg 2 (s 8) (v 1),                   -- 4-way bank conflict load!
  v_add 3 (v 2) (k 7),
  stg (s 9) (v 1) (v 3),               -- 4-way bank conflict store!
  s_end
]

end LambdaGPU.Kernels
