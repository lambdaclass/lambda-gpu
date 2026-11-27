# `lambda-gpu` (λ-GPU)

**A formally verified, zero-CPU-compromise 64-bit Tile-Dataflow + SIMT Compute GPU built from scratch in Lean 4 + [Sparkle HDL](https://github.com/Verilean/sparkle).**

One Lean 4 codebase holds the **formal ISA specification**, **33 machine-checked zero-`sorry` proofs**, **verified Triton-style Tile compiler**, **golden simulator**, **Sparkle RTL**, and **emitted SystemVerilog** — verified bit-for-bit in **Verilator** and synthesized for **Xilinx 7-series FPGAs** in **Yosys**.

---

## Architectural Highlights

- **Zero-Compromise 64-Bit Native GPU ISA (`λISA-64`):**
  - **Explicit Scalar + Vector + Matrix Split:** 64 × 32-bit `SGPR`s per warp (`SALU`), 128 × 32-bit `VGPR`s/lane (`VALU`, 3R1W replicated-RAM), and dedicated Blackwell-style **`TMEM` accumulator tiles** (`T0`: 16 × 32-bit regs beside `W_MMA`, zero VGPR port pressure).
  - **Unified 8-Bit Source Operand Namespace (RDNA-style):** Every `src0/src1/src2` encodes `VGPR (0..127)`, `SGPR (128..191)`, or `inline const / LANE_ID (192..255)` — zero-cost scalar-to-vector broadcast in every instruction and full 32-bit `MOVI` immediates.
  - **Explicit `EXEC` Mask + `P1..P3` Per-Lane Predication:** Branchless short `if/else` (`@P1` / `@!P1`) and RDNA-style `S_AND_SAVEEXEC` / `S_XOR_EXEC` / `S_OR_EXEC` divergence — zero hidden hardware IPDOM stack.
  - **Hardware Tile Queues (`TQUEUE` `Q0`/`Q1`) + Async 2D `DMA_PUSH` + 16-MAC/cycle `W_MMA`:** Replaces brittle manual `mbarrier` double-buffering with bounded hardware FIFO backpressure and SASS-style 4-barrier async sync (`waitMask(4)` + `depBar(2)`).
  - **4-Bank Coalescing Global Memory + 4-Bank Shared Scratchpad SRAM (`LDS`/`STS`) + Single-Cycle `V_SHFL` Crossbar + `V_DP4A` (packed 4×INT8) + Proved `BF16` Multiplier.**
  - **2×2 Multi-Core Mesh (`lambdaMesh2x2`):** 4 independent 3-Engine `TileCore`s (**64 concurrent threads**, **64 MACs/cycle aggregate matrix peak**) with formally verified deadlock-free XY Tile NoC routing.

---

## Verified Results (Real Measurements)

### 1. Verilator Co-Simulation — Phase 1+2 Base SIMT Core (`sim/lambda_gpu_core.sv`)
All **8/8 kernels** match the Lean Golden Model bit-for-bit (with `reduceSum_shfl` & `dp4a_int8x4` also verified 3-way on Sparkle's pure Lean Signal Simulator):

| Kernel | Warps | Cycles | Retired | CPI | Coalesced Hits | Status |
|---|---:|---:|---:|---:|---:|---|
| `vecAdd_8` | 1 | 23 | 22 | 1.05 | 6 | PASS |
| `matMul_4x4` | 1 | 183 | 182 | 1.01 | 36 | PASS |
| `reduceSum_shfl` (`V_SHFL XOR`) | 1 | 10 | 9 | 1.11 | 2 | PASS |
| `divergent_pred` (`@P1`/`@!P1`) | 1 | 9 | 8 | 1.12 | 2 | PASS |
| `exec_divergence` (`S_AND_SAVEEXEC`) | 1 | 13 | 12 | 1.08 | 2 | PASS |
| `dp4a_int8x4` (`V_DP4A`) | 1 | 10 | 9 | 1.11 | 3 | PASS |
| `multiWarp_shared_bar` (16 threads, `STS`/`S_BAR`/`LDS`) | 4 | 49 | 48 | 1.02 | 16 | PASS |
| `bank_conflict_ser` (4-way Bank-0 conflict fallback) | 1 | 16 | 7 | 2.29 | 0 | PASS |

### 2. Verilator Co-Simulation — Phase 3 TileCore (`sim/lambda_gpu_tile_core.sv`) & Ablation
All **5/5 kernels** match the Lean Golden Model bit-for-bit:

| Kernel | Warps | Cycles | Retired | Matrix MACs | DMA Tiles | Effective MACs/Cyc | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `matMul_4x4_valu` (Baseline Vector `V_MAC`) | 1 | 183 | 182 | 0 | 0 | — | PASS |
| `tileGemm_4x4_wmma` (`DMA_PUSH`+`TQUEUE`+`W_MMA`+`TMEM`) | 1 | **29** | **16** | 64 | 2 | 2.21 | PASS |
| `warpSpec_gemm_4x8x4` (2-Warp Producer/Consumer) | 2 | **61** | 44 | 128 | 4 | 2.10 | PASS |
| `fused_flash_attn_4x4` (`Q×Kᵀ → ReLU/Norm → P×V`) | 1 | **63** | 38 | 128 | 4 | 2.03 | PASS |
| `multiWarp_shared_bar` (4 Warps × 4 Lanes) | 4 | 49 | 48 | 0 | 0 | — | PASS |

- **4×4 GEMM Ablation Speedup:** `183 → 29 cycles` = **6.31× faster** (**11.4× fewer retired instructions**).

### 3. Verilator Co-Simulation — Phase 4 2×2 Multi-Core Mesh (`sim/lambda_gpu_mesh_2x2.sv`)
Running 4 cores concurrently (2 Attention Heads + 2-Warp FFN Up + FFN Down):
- **Wall Cycles:** `62` | **Aggregate Retired:** `136` | **Aggregate Matrix MACs:** `448` | **DMA Tiles:** `14` | **Effective MACs/cyc:** `7.23` — **4/4 cores PASS bit-for-bit!**

### 4. Yosys Xilinx 7-Series FPGA Synthesis (`scripts/yosys_ppa.sh`)
Zero latches, clean `DSP48E1` + distributed RAM inference across all modules:

| Module | Est. Logic Cells (LCs) | Flip-Flops | DSP48E1 | RAM32M / RAM64M | Latches |
|---|---:|---:|---:|---:|---:|
| `saluSig` (32-bit Scalar ALU) | 338 | 0 | 3 | 0 | 0 |
| `valuSig` (32-bit Lane ALU + MAC + DP4A) | 621 | 0 | 15 | 0 | 0 |
| `bf16MulSig` (Proved BFloat16 Multiplier) | **22** | 0 | **1** | 0 | 0 |
| `lambdaCore` (4-Lane × 4-Warp SIMT Core) | 7,285 | 798 | 63 | 1,136 | 0 |
| `lambdaTileCore` (+ `TQUEUE` + DMA + `W_MMA` + `TMEM`) | **8,867** | 1,543 | 112 | 1,264 | 0 |

- **Throughput / Area Win:** Adding the full Tile-Dataflow + 16-MAC/cycle Matrix Engine costs only **+21.7% LCs** (`7,285 → 8,867`) while delivering **6.31× GEMM speedup** = **5.18× higher GEMM Throughput per Logic Cell** (and **3.55× higher Throughput per DSP48E1**).

### 5. Formal Verification Inventory (33 Theorems, **Zero `sorry`**, 5/5 Bug-Injection Rejections)
- **ISA Codec & Masks (`LambdaGPU/Proofs/CodecProofs.lean`):** Exact 64-bit bijection (`decodeRaw_encodeRaw`, `encodeRaw_decodeRaw`), `mkMovi_imm32`, `EXEC` divergence disjointness & completeness, `rdna_exec_if_else_restore`, `dp4aSpec_comm`.
- **RTL ≡ Spec Bit-Exactness (`LambdaGPU/Proofs/ALUProofs.lean`, `BF16Proofs.lean`):** `valuSig_eq_spec`, `saluSig_eq_spec`, `dp4aSig_eq_spec`, `activeMaskSig_eq_spec`, `sext8to32_eq`, `sext16to32_eq`, `bf16MulSig_eq_spec`, `bf16MulSpec_one_left`, `bf16MulSpec_zero_left`.
- **Concurrency & Async Safety (`LambdaGPU/Proofs/SchedulerProofs.lean`):** 4-warp scheduler work-conserving, soundness, and **K=4 bounded starvation-freedom** (`rrSelect4_bounded_wait_4`); `TQUEUE` capacity/no-overflow invariant (`tqueue_never_overflows`); SASS 4-barrier drain guarantee (`barrier_wait_guarantees_drained`); disjoint async commutativity (`async_commutes_when_disjoint`).
- **2×2 Tile NoC (`LambdaGPU/Proofs/NoCProofs.lean`):** Zero-axiom proofs of XY routing livelock-freedom (`xyNextHop_decreases_dist`), 2-hop bounded delivery (`xyNextHop_reaches_in_2_hops`), and Y→X turn prohibition (`xyNextHop_no_y_to_x_turn`).
- **Verified Tile Compiler (`LambdaGPU/Compiler/TileDSL.lean`):** `compileGemm4x4_barrier_safe`, `compileWarpSpecGemm_barrier_safe`, `compileFusedAttention_barrier_safe`.
- **Bug-Injection Audit (`scripts/bug_injection_test.sh`):** 5/5 injected classic GPU bugs rejected at compile time by Lean 4.

---

## Quick Start

```bash
nix develop
make all          # Build all proofs, emit all SystemVerilog, run Golden + Verilator Core/TileCore/2x2 Mesh + Axiom Audit
./scripts/bug_injection_test.sh
./scripts/yosys_ppa.sh
```
