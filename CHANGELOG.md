# Changelog — `lambda-gpu` (λ-GPU)

All notable architectural milestones, verification runs, and PPA/timing results in `lambda-gpu` are logged here.

## [2.0.0] — 2026-11-27 (Zero-Sparkle Release on `lambda-hdl` v0.4)

### Changed
- **100% Sparkle Removal**: Deleted all Sparkle dependencies and legacy `LambdaGPU/RTL/*`, `Smoke*.lean`, and `*CoSimGen.lean` files (archived v1 Sparkle `.sv` baselines under `bench/v1_sparkle/` for reproducible side-by-side Yosys PPA & timing comparisons).
- **Rebuilt ALUs & BFloat16 on `LambdaHDL.HExpr`** ([ALU.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ALU.lean), [BF16.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/BF16.lean), [ALUProofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/ALUProofs.lean), [BF16Proofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/BF16Proofs.lean)):
  - `dp4aExpr_eval_eq_spec`, `saluExpr_eval_eq_spec`, `valuExpr_eval_eq_spec`, `bf16MulExpr_eval_eq_spec`, and `bf16AddExpr_eval_eq_spec` are **1-line `rfl` proofs** and remain bit-exact after `LambdaHDL.HExpr.opt` via `eval_opt`.
  - Added full `bf16AddSpec`/`bf16AddExpr`, `bf16MacSpec`/`bf16MacExpr`, and wire-factored linear-size `bf16MulWire`/`bf16AddWire`/`bf16MacWire` DAG builders.

### Added
- **4-Stage Pipelined `PipedTileCore` on `lambda-hdl` v0.4** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - 4-stage pipeline (`IF → ID/RF → EX → WB`) with non-blocking warp replay on Stage 1 scoreboard/queue hazards (zero head-of-line blocking across warps!).
  - **19 explicit `MemKind.syncBRAM` memories** (`imem`, 2×`sgpr`, 12×`vgpr`, 4-bank `smem`) inferring **15 true Xilinx Block RAMs (`1 × RAMB36E1` + `14 × RAMB18E1`)** and **9.88× fewer LUTRAMs** (`128` vs. `1,264`).
  - **External 128-bit Split-Transaction DRAM Bus** with 4-warp concurrent non-blocking `LDG`, pipelined 4-beat `DMA_PUSH`, and automatic coalesced / broadcast / scattered LSU serialization.
  - **K-Pipelined Matrix Engine** (`4 INT32 + 4 BF16 MACs/cycle`, 16 cycles/tile) supporting BOTH `W_MMA_I8` AND native **`W_MMA_BF16`** — guided by `LambdaHDL.Estimate.reportPPA` to cut critical-path depth by **2.79×** (`162 → 58` est. LUT-eq) and `DSP48E1` count from `112 → 48`!
  - **Direct Core-to-Core `TILE_SEND` Hardware Tile NoC TX/RX** streaming 4×4 tiles straight from `TMEM` into remote `Q0`/`Q1` with **0 DRAM bytes spilled**.
  - Formal `HAssert` invariants on `TQUEUE` occupancy/allocation + in-Lean static PPA & Bluespec/Koika Rule Schedule report (`39` atomic rules, `673/741` pairs Conflict-Free!).
- **True Hierarchical 2×2 Multi-Core Mesh (`LambdaMesh2x2`)** ([Mesh2x2.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2.lean)):
  - Instantiates `4 × PipedTileCore` (`u_core0`..`u_core3`) via `SubModInst` (preserving module boundaries through CIRCT `firtool`, `213 KB` vs. Sparkle's `631 KB` flattened monolith!).
  - 1-cycle registered 4×4 Direct Hardware Tile NoC router.

### Verified (100% Bit-for-Bit Pass)
- **CIRCT `firtool 1.163.0` + Verilator 5.054 (`PipedTileCore`)**: **32/32 runs PASS** (16 kernels × `{DRAM_LATENCY=1, DRAM_LATENCY=50}`), including **17.64× GEMM ablation** (`2,328 → 132 cyc`), **3.27× SIMT latency hiding** (`592 → 181 cyc`), **1.59× warp-specialized double-buffered overlap** (`408 → 257 cyc`), and bit-exact native **`W_MMA_BF16`**.
- **Direct SV Verilator (`gen/PipedTileCore.sv`)**: **32/32 runs PASS** bit-for-bit.
- **Hierarchical 2×2 Mesh (`LambdaMesh2x2_firtool.sv`)**: PASS at both `DRAM_LATENCY=1` (`131` wall cycles) and `DRAM_LATENCY=50` (`179` wall cycles), `256` aggregate MMA MACs (3-stage INT32 Attention `Y = ((Q×Kᵀ)×V)×W_O` + concurrent Core 3 BF16 GEMM head), **2 direct Tile NoC hops**, **0 DRAM bytes spilled for intermediates `S` and `O`**!
- **Yosys Xilinx 7-Series PPA & `ABC9` Timing (`PipedTileCore` vs. Sparkle v1)**:
  - **8,709 LCs** (vs. 8,867 v1), **48 `DSP48E1`** (vs. 112 v1, **2.33× fewer**), **15 BRAMs** (`1 RAMB36E1` + `14 RAMB18E1` vs. 0 v1), **128 LUTRAMs** (vs. 1,264 v1, **9.88× fewer**), **0 latches**.
  - `ABC9` AIG depth **`55` (avg `3.83`)** vs. **`107` (avg `11.15`)** (**2.91× shallower avg**), mapped `levB = 29` (vs. `35` v1).
- **Lean 4 Proofs & Audits**: **33 zero-`sorry` theorems** verified via `#print axioms` + **5/5 injected GPU bugs rejected** at compile time.

---

## [1.0.0] — 2026-11-27 (Initial Sparkle Baseline — Archived in `bench/v1_sparkle/`)

### Verified Baseline Numbers
- 33 zero-`sorry` Lean 4 theorems + 5/5 bug-injection rejections.
- `lambdaCore` (unpipelined 4×4 SIMT): 7,285 LCs, 798 FFs, 63 DSP48E1, 1,136 `RAM64M` LUTRAMs, 0 latches; `matMul_4x4` = 183 cycles; 8/8 Verilator kernels PASS.
- `lambdaTileCore` (unpipelined + `TQUEUE` + DMA + `W_MMA` + `TMEM`): 8,867 LCs, 1,543 FFs, 112 DSP48E1, 1,264 `RAM32M`/`RAM64M` LUTRAMs, 0 latches; `tileGemm_4x4_wmma` = 29 cycles (6.31× faster cycles, 5.18× throughput/LC); 5/5 Verilator kernels PASS.
- `lambdaMesh2x2` (Sparkle flattened 631 KB SV): 62 wall cycles, 448 MACs, 4/4 cores PASS.
