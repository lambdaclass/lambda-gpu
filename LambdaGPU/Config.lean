/-!
# λ-GPU Configuration (`LambdaGPU.Config`)

Parameterized hardware configuration shared by the pure Lean golden model,
formal proofs, `lambda-hdl` RTL generators, and Verilator testbenches.
-/

namespace LambdaGPU

structure GPUConfig where
  /-- Number of SIMD/SIMT lanes per warp (ISA supports up to 32). -/
  numLanes     : Nat := 4
  /-- Number of resident warps per compute core. -/
  numWarps     : Nat := 4
  /-- Number of compute cores in the mesh. -/
  numCores     : Nat := 1
  /-- Physical VGPRs per lane per warp (ISA addresses up to 128). -/
  numVgprs     : Nat := 64
  /-- Physical SGPRs per warp (ISA addresses up to 64). -/
  numSgprs     : Nat := 64
  /-- Program memory words (64-bit instructions). -/
  imemWords    : Nat := 256
  /-- Global memory words (32-bit words). -/
  gmemWords    : Nat := 1024
  /-- Shared scratchpad memory words per core (32-bit words). -/
  smemWords    : Nat := 256
  /-- Number of hardware tile queues per core (Q0..Q3). -/
  numTileQueues : Nat := 4
  /-- Tile dimension (e.g., 4 means 4×4 tiles = 16 words). -/
  tileDim      : Nat := 4
  deriving Repr, DecidableEq

/-- Phase 1 vertical-slice config: 1 core × 1 warp × 4 lanes. -/
def defaultPhase1Config : GPUConfig :=
  { numLanes := 4, numWarps := 1, numCores := 1, numVgprs := 32, numSgprs := 32 }

/-- Phase 2 full SIMT core config: 1 core × 4 warps × 4 lanes. -/
def defaultPhase2Config : GPUConfig :=
  { numLanes := 4, numWarps := 4, numCores := 1, numVgprs := 64, numSgprs := 64 }

/-- Phase 4 multi-core mesh config: 2×2 cores × 4 warps × 4 lanes. -/
def defaultMeshConfig : GPUConfig :=
  { numLanes := 4, numWarps := 4, numCores := 4, numVgprs := 64, numSgprs := 64 }

end LambdaGPU
