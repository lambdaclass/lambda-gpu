# `lambda-gpu` (λ-GPU) v2.1

**A from-scratch, zero-CPU-compromise, formally verified 64-bit Tile-Dataflow + SIMT Compute GPU (`λISA-64`) with a 2-Stage Pipelined BF16 Matrix Engine and Z3-Verified ARM AMBA AXI4 128-Bit Interface — built in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) v0.6 (ZERO Sparkle, ZERO `sorry`, CIRCT `firtool` + Verilator + Yosys Xilinx 7-Series verified).**

---

## Architectural Highlights (v2.1)

- **100% Native 64-bit GPU ISA (`λISA-64`)** — Zero RISC-V/CPU compromise: 4-bit SASS async barrier `waitMask`, 2-bit `depBar`, 3-bit lane predication (`EXEC`, `UNIFORM`, `P1..P3` / `!P1..P3`), unified operands (VGPR / SGPR / inline constants / `LANE_ID`), `V_MAC`, `V_DP4A`, `V_SHFL`, RDNA-style `S_AND_SAVEEXEC` / `S_XOR_EXEC` / `S_OR_EXEC`, `DMA_PUSH`, `W_MMA_I8`, **`W_MMA_BF16`**, `T_CLEAR`, `T_MOV`, and **`TILE_SEND`**.
- **4-Stage Pipelined `PipedTileCore` (`IF → ID/RF → EX → WB`) + 2-Stage Pipelined `W_MMA_BF16`** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - 4-warp Round-Robin interleaving with **non-blocking warp replay** on scoreboard/TQUEUE hazards (zero head-of-line blocking!).
  - **2-Stage Pipelined Matrix Engine (`M0`: multiply → `mma_p_*` → `M1`: accumulate)** using **`K`-outer / `Row`-inner** iteration (`mma_step[3:2]=k, [1:0]=row`), achieving **zero RAW hazards**, exact `k = 0..3` BF16 accumulation order, and slashing Yosys Xilinx `ABC9` mapped box depth **`levB` from `35` (Sparkle v1) → `29` (v2.0) → `22` (v2.1)**!
  - **15 true Xilinx Block RAMs** (`1 × RAMB36E1` IMEM + `14 × RAMB18E1` SGPR/VGPR) via `lambda-hdl`'s explicit `MemKind.syncBRAM` — eliminating **9.88×** of Sparkle v1's LUTRAM bloat!
  - **External 128-bit Split-Transaction DRAM Bus** with 4-warp concurrent non-blocking `LDG`, pipelined 4-beat `DMA_PUSH`, and automatic coalesced / broadcast / scattered LSU serialization.
  - **Direct Core-to-Core `TILE_SEND` Hardware Tile NoC** streaming 4×4 tiles directly from `TMEM` into remote cores' `Q0`/`Q1` with **0 DRAM bytes spilled**.
- **Hierarchical ARM AMBA AXI4 128-Bit GPU Core (`LambdaGPUCoreAXI4`)** ([CoreAXI4.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/CoreAXI4.lean)):
  - Instantiates `u_core : PipedTileCore` + `lambda-hdl` v0.6's formally verified `u_axi4 : SplitToAXI4Bridge` (all 7 ARM IHI 0022E stability `HAssert`s proved **UNSAT** for all $t \in [0, \infty)$ by Z3 unbounded $k$-induction!).
  - Verified in Verilator under **live staggered `ARREADY`/`AWREADY`/`WREADY` backpressure** (`10/10` runs PASS, 0 assertion violations!).
- **True Hierarchical 2×2 Multi-Core Mesh (`LambdaMesh2x2`)** ([Mesh2x2.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2.lean)):
  - Preserves **`4 × PipedTileCore` (`u_core0`..`u_core3`)** through **CIRCT `firtool 1.163.0`**, Verilator, and Yosys (`~220 KB` vs. Sparkle's `631 KB` flattened monolith!).
- **Machine-Checked Formal Verification (Zero `sorry`)**:
  - **33 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 injected real GPU bugs rejected** at compile time ([bug_injection_test.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/bug_injection_test.sh)) + **11 live RTL `HAssert` invariants** (4 `TQUEUE` + 7 ARM AXI4).

---

## Verified Benchmark & PPA Results (v2.1)

### 1. Verilator 5.054 Bit-for-Bit Verification — `PipedTileCore` (`CIRCT firtool` SV & Direct SV)
All **16 kernels × {1-cycle DRAM, 50-cycle external DRAM} = 32/32 runs PASS** bit-for-bit on BOTH `firtool` SV and Direct SV (64/64 total!) against Lean's pure Golden oracle ([Golden.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Golden.lean)):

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
| `tileGemm_4x4_wmma` | `DMA_PUSH` + 2-Stage `W_MMA_I8` + `TMEM` | 86 | **134** | 64 | 8 / 4 | PASS |
| `bf16_gemm_4x4_wmma` | Native **2-Stage `W_MMA_BF16`** (bit-exact!) | 86 | **134** | 64 | 8 / 4 | PASS |
| `warpSpec_gemm_4x8x4` | 2-Warp Producer/Consumer `TQUEUE` | 127 | 177 | 128 | 16 / 4 | PASS |
| `fused_flash_attn_4x4` | 3-Engine Fused Attention (`Q×Kᵀ→ReLU→×V`) | 196 | 292 | 128 | 16 / 8 | PASS |
| `latHide_1warp_16w` | 1-Warp baseline (50-cyc DRAM) | 200 | 592 | 0 | 8 / 4 | PASS |
| `latHide_4warp_16w` | **4-Warp SIMT Latency Hiding** | 98 | **181** | 0 | 8 / 4 | PASS |
| `tiledGemm_4x16x4_1warp` | 1-Warp K-tiled GEMM baseline | 216 | 408 | 256 | 32 / 4 | PASS |
| `tiledGemm_4x16x4_2warp_spec` | **2-Warp Double-Buffered `DMA`+`W_MMA`** | 187 | **259** | 256 | 32 / 4 | PASS |

**Key Measured Ablations at Realistic 50-Cycle External DRAM Latency:**
- **Tile-Dataflow vs. SIMT GEMM (`4×4`)**: `2,328 cyc → 134 cyc` (**`17.37×` faster!**)
- **4-Warp SIMT Latency Hiding (`16 words`)**: `592 cyc (408 stall) → 181 cyc (98 stall)` (**`3.27×` faster!**)
- **Warp-Specialized Double-Buffered Overlap (`4×16×4`)**: `408 cyc → 259 cyc` (**`1.58×` faster!**)

### 2. ARM AMBA AXI4 128-Bit Core (`LambdaGPUCoreAXI4_firtool.sv`) — Live Backpressure Verification
**10/10 runs PASS** (`vecAdd`, `tileGemm_4x4_wmma`, `bf16_gemm_4x4_wmma`, `fused_flash_attn_4x4`, `tiledGemm_4x16x4_2warp_spec` × `{1c, 50c DRAM}`) under live staggered `ARREADY`/`AWREADY`/`WREADY` backpressure with **0 ARM AXI4 `HAssert` violations**!

### 3. Hierarchical 2×2 Mesh + Direct Hardware Tile NoC (`LambdaMesh2x2_firtool.sv`)
Heterogeneous 4-core execution: `Core 0 (S = Q×Kᵀ) --TILE_SEND--> Core 1 (O = S×V) --TILE_SEND--> Core 2 (Y = O×W_O → DRAM)` + concurrent `Core 3 (BF16 GEMM)`:
- **1-Cycle DRAM**: `137` wall cycles | `256` aggregate MMA MACs | `2` direct Tile NoC hops | **0 DRAM bytes spilled for `S` & `O`** | **PASS**
- **50-Cycle DRAM**: **`185` wall cycles** (only +48 cyc overhead across 3 dependent attention stages!) | `256` aggregate MMA MACs | `2` direct Tile NoC hops | **0 DRAM bytes spilled for `S` & `O`** | **PASS**

### 4. Yosys Xilinx 7-Series PPA & `ABC9` Timing (`Sparkle v1` vs. `lambda-hdl v2.1`)

| Metric (`synth_xilinx -family xc7`) | Sparkle v1 Unpipelined `lambdaTileCore` | **`lambda-hdl` v2.1 4-Stage `PipedTileCore`** | Delta |
|---|---:|---:|---:|
| **Estimated Logic Cells (LCs)** | 8,867 | **8,891** | Parity (while adding 4-stage pipe + 2-stage BF16 + 128b DRAM + NoC!) |
| **DSP48E1 Slices** | 112 | **48** | **`2.33×` fewer DSPs** |
| **True Xilinx Block RAMs** | **0** | **`15` (`1 RAMB36E1` + `14 RAMB18E1`)** | **Real BRAMs for IMEM, SGPR, VGPR** |
| **Distributed LUTRAMs** | 1,264 (`RAM32M`/`RAM64M`) | **128 (`RAM64X1S`)** | **`9.88×` fewer LUTRAMs** |
| **Flip-Flops / Latches** | 1,543 / 0 | **3,755 / 0** | 0 latches |
| **Yosys `ABC9` Pre-Map AIG Depth (`lev`, avg)** | 107 (avg 11.15) | **53 (avg 3.47)** | **`2.02×` peak / `3.21×` avg shallower** |
| **Yosys `ABC9` Mapped LUT Depth (`lev`, avg)** | 27 (avg 3.33) | **20 (avg 1.69)** | **`1.35×` peak / `1.97×` avg shallower** |
| **Yosys `ABC9` Mapped Box Depth (`levB`)** | **35** | **22** (down from 29 in v2.0!) | **`1.59×` shallower box-aware critical path!** |
| **2×2 Mesh Hierarchy** | 631 KB flattened monolith | **True hierarchical (`4 × PipedTileCore`)** | **Preserved through CIRCT `firtool` & Yosys** |

> **Honest Scope Note**: Compared to full-featured open-source GPUs like `Vortex` (full RV32IMAF + L1/L2 caches + full FP32), `lambda-gpu` targets a compact, formally verified ML/Tile-Dataflow compute core (`INT32` + `DP4A` + 2-stage pipelined `BF16` + hardware `TQUEUE`/`TMEM`/`TILE_SEND` + verified 128-bit ARM AXI4 interface).

---

## Quick Start

```bash
nix develop
make all          # Build Lean + 33 proofs + static check + emit FIRRTL/SV + CIRCT firtool + Verilator (32 core + 2x2 Mesh + 10 AXI4 runs) + Axiom Audit + 5/5 Bug-Injection Audit
make yosys        # Run Yosys Xilinx 7-series PPA & ABC9 timing comparison (Sparkle v1 vs lambda-hdl v2.1)
```
