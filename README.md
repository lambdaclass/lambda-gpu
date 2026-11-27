# `lambda-gpu` (λ-GPU) v2.0

**A from-scratch, zero-CPU-compromise, formally verified 64-bit Tile-Dataflow + SIMT Compute GPU (`λISA-64`) built in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) — ZERO Sparkle, ZERO `sorry`, CIRCT `firtool` + Verilator + Yosys Xilinx 7-Series verified.**

---

## Architectural Highlights (v2.0)

- **100% Native 64-bit GPU ISA (`λISA-64`)** — Zero RISC-V/CPU compromise: 4-bit SASS async barrier `waitMask`, 2-bit `depBar`, 3-bit lane predication (`EXEC`, `UNIFORM`, `P1..P3` / `!P1..P3`), unified operands (VGPR / SGPR / inline constants / `LANE_ID`), `V_MAC`, `V_DP4A`, `V_SHFL`, RDNA-style `S_AND_SAVEEXEC` / `S_XOR_EXEC` / `S_OR_EXEC`, `DMA_PUSH`, `W_MMA_I8`, **`W_MMA_BF16`**, `T_CLEAR`, `T_MOV`, and **`TILE_SEND`**.
- **4-Stage Pipelined `PipedTileCore` (`IF → ID/RF → EX → WB`)** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - 4-warp Round-Robin interleaving with **non-blocking warp replay** on scoreboard/TQUEUE hazards (zero head-of-line blocking!).
  - **15 true Xilinx Block RAMs** (`1 × RAMB36E1` IMEM + `14 × RAMB18E1` SGPR/VGPR) via `lambda-hdl`'s explicit `MemKind.syncBRAM` — eliminating **9.88×** of Sparkle v1's LUTRAM bloat!
  - **External 128-bit Split-Transaction DRAM Bus** with 4-warp concurrent non-blocking `LDG`, pipelined 4-beat `DMA_PUSH`, and automatic coalesced / broadcast / scattered LSU serialization.
  - **K-Pipelined Matrix Engine** (`4 INT32 + 4 BF16 MACs/cycle`) with double-buffered `TQUEUE` (`Q0`, `Q1`) and on-core `TMEM` accumulator.
  - **Direct Core-to-Core `TILE_SEND` Hardware Tile NoC** streaming 4×4 tiles directly from `TMEM` into remote cores' `Q0`/`Q1` with **0 DRAM bytes spilled**.
- **True Hierarchical 2×2 Multi-Core Mesh (`LambdaMesh2x2`)** ([Mesh2x2.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2.lean)):
  - Preserves **`4 × PipedTileCore` (`u_core0`..`u_core3`)** through **CIRCT `firtool 1.163.0`**, Verilator, and Yosys (`213 KB` vs. Sparkle's `631 KB` flattened monolith!).
- **Machine-Checked Formal Verification (Zero `sorry`)**:
  - **33 zero-`sorry` Lean 4 theorems** covering ISA codec bijections, SIMT divergence partition/restoration, `lambda-hdl` ALU & optimizer equivalence (`rfl` + `eval_opt`), BFloat16 multiply/add/MAC equivalence & algebraic laws, warp scheduler work-conservation & bounded-wait fairness, `TQUEUE` non-overflow, SASS barrier soundness, XY-routing deadlock freedom, and TileDSL compiler barrier safety.
  - **5/5 injected real GPU bugs rejected** at compile time ([bug_injection_test.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/bug_injection_test.sh)).
  - **4 formal `HAssert` invariants** embedded directly in RTL (`TQUEUE` overflow & allocation safety).

---

## Verified Benchmark & PPA Results

### 1. Verilator 5.054 Bit-for-Bit Verification — `PipedTileCore` (`CIRCT firtool` SV & Direct SV)
All **16 kernels × {1-cycle DRAM, 50-cycle external DRAM} = 32/32 runs PASS** bit-for-bit against Lean's pure Golden oracle ([Golden.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Golden.lean)):

| Kernel | Feature Exercised | 1-Cycle DRAM (cyc) | **50-Cycle DRAM (cyc)** | MMA MACs | DRAM Rd/Wr | Status |
|---|---|---:|---:|---:|---:|---:|
| `vecAdd` | Coalesced 128-bit `LDG`/`STG` | 160 | 552 | 0 | 8 / 4 | PASS |
| `matMul_4x4_simt` | SIMT `V_MAC` + broadcast `LDG` | 760 | 2,328 | 0 | 32 / 4 | PASS |
| `reduceSum_shfl` | `V_SHFL XOR` butterfly reduction | 37 | 86 | 0 | 1 / 1 | PASS |
| `divergent_pred` | Branchless `@P1`/`@!P1` predication | 33 | 82 | 0 | 1 / 1 | PASS |
| `exec_divergence` | RDNA `S_AND_SAVEEXEC`/`XOR`/`OR` | 49 | 98 | 0 | 1 / 1 | PASS |
| `dp4a_int8x4` | Packed 4×INT8 `V_DP4A` | 38 | 136 | 0 | 2 / 1 | PASS |
| `multiWarp_shared_bar` | 4 Warps × 4-Bank `SMEM` + `S_BAR` | 71 | 118 | 0 | 4 / 4 | PASS |
| `bankConflict_4way` | 4-way scattered LSU serialization | 32 | 81 | 0 | 4 / 4 | PASS |
| `tileGemm_4x4_wmma` | `DMA_PUSH` + `W_MMA_I8` + `TMEM` | 84 | **132** | 64 | 8 / 4 | PASS |
| `bf16_gemm_4x4_wmma` | Native **`W_MMA_BF16`** (bit-exact!) | 84 | **132** | 64 | 8 / 4 | PASS |
| `warpSpec_gemm_4x8x4` | 2-Warp Producer/Consumer `TQUEUE` | 125 | 175 | 128 | 16 / 4 | PASS |
| `fused_flash_attn_4x4` | 3-Engine Fused Attention (`Q×Kᵀ→ReLU→×V`) | 192 | 288 | 128 | 16 / 8 | PASS |
| `latHide_1warp_16w` | 1-Warp baseline (50-cyc DRAM) | 200 | 592 | 0 | 8 / 4 | PASS |
| `latHide_4warp_16w` | **4-Warp SIMT Latency Hiding** | 98 | **181** | 0 | 8 / 4 | PASS |
| `tiledGemm_4x16x4_1warp` | 1-Warp K-tiled GEMM baseline | 216 | 408 | 256 | 32 / 4 | PASS |
| `tiledGemm_4x16x4_2warp_spec` | **2-Warp Double-Buffered `DMA`+`W_MMA`** | 185 | **257** | 256 | 32 / 4 | PASS |

**Key Measured Ablations at Realistic 50-Cycle External DRAM Latency:**
- **Tile-Dataflow vs. SIMT GEMM (`4×4`)**: `2,328 cyc → 132 cyc` (**`17.64×` faster!**)
- **4-Warp SIMT Latency Hiding (`16 words`)**: `592 cyc (408 stall) → 181 cyc (98 stall)` (**`3.27×` faster!**)
- **Warp-Specialized Double-Buffered Overlap (`4×16×4`)**: `408 cyc → 257 cyc` (**`1.59×` faster!**)

### 2. Hierarchical 2×2 Mesh + Direct Hardware Tile NoC (`LambdaMesh2x2_firtool.sv`)
Heterogeneous 4-core execution: `Core 0 (S = Q×Kᵀ) --TILE_SEND--> Core 1 (O = S×V) --TILE_SEND--> Core 2 (Y = O×W_O → DRAM)` + concurrent `Core 3 (BF16 GEMM)`:
- **1-Cycle DRAM**: `131` wall cycles | `256` aggregate MMA MACs | `2` direct Tile NoC hops | **0 DRAM bytes spilled for `S` & `O`** | **PASS**
- **50-Cycle DRAM**: **`179` wall cycles** (only +48 cyc overhead across 3 dependent attention stages!) | `256` aggregate MMA MACs | `2` direct Tile NoC hops | **0 DRAM bytes spilled for `S` & `O`** | **PASS**

### 3. Yosys Xilinx 7-Series PPA & `ABC9` Timing (`Sparkle v1` vs. `lambda-hdl v2`)

| Metric (`synth_xilinx -family xc7`) | Sparkle v1 Unpipelined `lambdaTileCore` | **`lambda-hdl` v2 4-Stage `PipedTileCore`** | Delta |
|---|---:|---:|---:|
| **Estimated Logic Cells (LCs)** | 8,867 | **8,709** | **-158 LCs** (with BF16 + 4-stage pipe + 128b DRAM + NoC!) |
| **DSP48E1 Slices** | 112 | **48** | **`2.33×` fewer DSPs** |
| **True Xilinx Block RAMs** | **0** | **`15` (`1 RAMB36E1` + `14 RAMB18E1`)** | **Real BRAMs for IMEM, SGPR, VGPR** |
| **Distributed LUTRAMs** | 1,264 (`RAM32M`/`RAM64M`) | **128 (`RAM64X1S`)** | **`9.88×` fewer LUTRAMs** |
| **Flip-Flops / Latches** | 1,543 / 0 | **3,616 / 0** | 0 latches |
| **Yosys `ABC9` Pre-Map AIG Depth (`lev`, avg)** | 107 (avg 11.15) | **55 (avg 3.83)** | **`1.95×` peak / `2.91×` avg shallower** |
| **Yosys `ABC9` Mapped Box Depth (`levB`, avg)** | 35 (avg 3.33) | **29 (avg 2.14)** | **`1.21×` peak / `1.56×` avg shallower** |
| **2×2 Mesh SV Size & Structure** | 631 KB flattened monolith | **213 KB hierarchical (`4 × PipedTileCore`)** | **`2.96×` smaller, true hierarchy** |

> **Honest Timing Caveat**: `PipedTileCore`'s remaining peak combinational cone (`levB = 29`) is the single-cycle `bf16MacWire` (`mul + add + CLZ + normalize` in one cycle, pinpointed directly by `LambdaHDL.Estimate.reportPPA`). Splitting `W_MMA_BF16` into a 2-stage `mul → add` pipeline is a clean next step to push Xilinx 7-series `Fmax` even higher. Similarly, compared to full-featured open-source GPUs like `Vortex` (full RV32IMAF + L1/L2 caches + full FP32), `lambda-gpu` targets a compact, formally verified ML/Tile-Dataflow compute core (`INT32` + `DP4A` + `BF16` + hardware `TQUEUE`/`TMEM`/`TILE_SEND`).

---

## Quick Start

```bash
nix develop
make all          # Build Lean + 33 proofs + static check + emit FIRRTL/SV + CIRCT firtool + Verilator (32 core runs + 2x2 Mesh) + Axiom Audit + 5/5 Bug-Injection Audit
make yosys        # Run Yosys Xilinx 7-series PPA & ABC9 timing comparison (Sparkle v1 vs lambda-hdl v2)
```
