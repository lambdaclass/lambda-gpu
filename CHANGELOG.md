# Changelog — `lambda-gpu` (λ-GPU)

All notable architectural milestones, verification runs, and PPA/timing results in `lambda-gpu` are logged here.

## [2.2.0] — 2026-11-27 (Full 4-Core AXI4+AXI4-Lite SoC, Z3 CEC BF16 Proof Closure, Native BF16 Fused Attention & Real ECP5 Post-Route Timing)

### Added
- **Full SoC-Ready 4-Core GPU (`LambdaMesh2x2SoC`)** ([Mesh2x2SoC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2SoC.lean), [tb_mesh_soc.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_mesh_soc.cpp)):
  - Preserves **10 true hierarchical submodules** through CIRCT `firtool 1.163.0`: `4 × PipedTileCore` + `4 × SplitToAXI4Bridge` + `1 × AXI4Mux4` (4→1 unified 128-bit ARM AXI4 DRAM Master with lossless `8b → 10b` ID widening) + `1 × AXI4LiteCSR` (32-bit ARM AXI4-Lite Host Control & Telemetry CSRs with auto-generated `gen/gpu_soc_csr.h`!).
  - **55 live RTL `HAssert` invariants** active simultaneously in hardware simulation (`4×4` TQUEUE + `4×7` Bridge + `7` AXI4Mux4 + `4` AXI4LiteCSR).
- **Live Z3 Combinational Equivalence Checking (`make cec`) — Closing the BF16 Wire-DAG ↔ Spec Gap** ([GenMain.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/GenMain.lean), [flake.nix](file:///home/unbalancedparen/projects/lambda-gpu/flake.nix)):
  - Proved **`bf16MulWire ≡ bf16MulExpr ≡ bf16MulSpec`** (`CEC_BF16Mul_wire_vs_spec.smt2` → **`unsat`** across all $2^{32}$ inputs!), **`bf16AddWire ≡ bf16AddExpr ≡ bf16AddSpec`** (`CEC_BF16Add_wire_vs_spec.smt2` → **`unsat`** across all $2^{32}$ inputs!), and **`valuExpr ≡ valuExpr.opt`** (`CEC_VALU_opt.smt2` → **`unsat`**), PLUS non-vacuity mutant `Mutant_CEC_BF16Mul_bug.smt2` → **`sat`**!
- **Native BFloat16 Vector Epilogue Ops (`V_BF16_RELU`, `V_BF16_MAX`) & End-to-End BF16 Fused Attention** ([ISA.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/ISA.lean), [ALU.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ALU.lean), [V2Kernels.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Kernels/V2Kernels.lean)):
  - Added `V_BF16_RELU` (`0x35`) and `V_BF16_MAX` (`0x36`) with `valuExpr_eval_eq_spec` still proved by `rfl`, powering 100% native **`bf16_fused_attn_4x4`** (`Q×Kᵀ [W_MMA_BF16] → V_BF16_RELU → ×V [W_MMA_BF16]`).
- **Real Open-Source Post-Route FPGA Place-and-Route Timing** ([pnr_ecp5.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/pnr_ecp5.sh)):
  - Full `yosys synth_ecp5` + `nextpnr-ecp5 --85k --package CABGA381 --speed 8 --out-of-context` placement & routing of `PipedTileCore`.

### Verified (100% Bit-for-Bit Pass)
- **Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`)**: PASS at BOTH 1-cycle (`221` wall cyc) AND 50-cycle DRAM (`276` wall cyc) under live staggered `ARREADY`/`AWREADY`/`WREADY` + AXI4-Lite `BREADY`/`RREADY` backpressure, `256` MMA MACs, **0 DRAM bytes spilled for intermediates `S` & `O` (`CoreWr=[0,0,4,4]`)**, and **0 violations across all 55 live `HAssert`s**!
- **Single-Core `PipedTileCore` (`firtool` SV + Direct SV)**: **68/68 runs PASS** (17 kernels × 2 DRAM latencies × 2 SV flows), including **`bf16_fused_attn_4x4`** (`180 cyc` @ 1c / `276 cyc` @ 50c DRAM, `128` BF16 MACs).
- **Z3 CEC Soundness Suite**: **3/3 positive CEC checks `unsat`** + **1/1 non-vacuity mutant `sat`**.
- **Real Post-Route FPGA Timing (`nextpnr-ecp5` on Lattice ECP5-85F-8, 40nm)**:
  - **`Fmax = 44.96 MHz`** (`10.36 ns` logic + `11.89 ns` routing = `22.24 ns`), **`17,300/83,640` LUT4s (`20%`)**, **`4,485/83,640` FFs (`5%`)**, 0 unrouted nets — and `nextpnr-ecp5`'s critical path (`vgpr → MULT18X18D → s3_v2`) matches `LambdaHDL.Estimate.reportPPA`'s prediction (`rule_ex_advance -> s3_v0..3`)!
- **Yosys Xilinx 7-Series PPA & `ABC9` Timing (`PipedTileCore`)**:
  - **8,873 LCs**, **48 `DSP48E1`** (`2.33×` fewer than Sparkle v1), **15 BRAMs**, **128 `RAM64X1S`**, **3,755 FFs / 0 latches**.
  - `ABC9` mapped box depth **`levB = 21`** (down from `35` in Sparkle v1 and `29` in v2.0 — **`1.67×` shallower!**), AIG depth **`52` (avg `3.43`)**.

---

## [2.1.0] — 2026-11-27 (2-Stage Pipelined BF16 MMA + Z3-Verified ARM AXI4 GPU Core on `lambda-hdl` v0.6)

### Added
- **2-Stage Pipelined `W_MMA_BF16` & `W_MMA_I8` Matrix Engine** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - Switched iteration to **`K`-outer / `Row`-inner** (`mma_step[3:2] = k`, `mma_step[1:0] = row`): consecutive cycles write distinct `tmem0` rows (`0, 1, 2, 3`), creating a 4-cycle distance before any row is re-read (**ZERO RAW hazards**, exact `k = 0..3` accumulation order for bit-exact non-associative BF16!).
  - Split `bf16MulWire` (`Stage M0`) → pipeline registers `mma_p_*` → `bf16AddWire` (`Stage M1`), eliminating `bf_c*_out` completely from the critical path!
- **Hierarchical ARM AMBA AXI4 128-Bit GPU Core (`LambdaGPUCoreAXI4`)** ([CoreAXI4.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/CoreAXI4.lean), [tb_core_axi4.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_core_axi4.cpp)):
  - Instantiates `u_core : PipedTileCore` + `lambda-hdl` v0.6's Z3-verified `u_axi4 : SplitToAXI4Bridge` (all 7 ARM IHI 0022E stability `HAssert`s proved **UNSAT** for all $t \in [0, \infty)$!) preserving true hierarchy through CIRCT `firtool 1.163.0`.
  - Added Verilator AXI4 128-bit DRAM Slave testbench with **live staggered `ARREADY`/`AWREADY`/`WREADY` backpressure** and 50-cycle read latency.

### Verified (100% Bit-for-Bit Pass)
- **Yosys Xilinx 7-Series `ABC9` Timing Depth Breakthrough (`PipedTileCore`)**:
  - Mapped box-aware depth **`levB` plummeted `35` (Sparkle v1) → `29` (v2.0) → `22` (v2.1)** (**`1.59×` shallower than Sparkle v1**, **`24%` shallower than v2.0**)!
  - Mapped LUT depth **`lev = 20` (avg `1.69`)** vs. Sparkle v1's **`27` (avg `3.33`)** (**`1.97×` shallower average depth!**), AIG depth **`53` (avg `3.47`)** vs. **`107` (avg `11.15`)** (**`3.21×` shallower average AIG depth!**).
  - Area: **8,891 LCs**, **48 `DSP48E1`** (`2.33×` fewer than Sparkle v1), **15 BRAMs** (`1 RAMB36E1` + `14 RAMB18E1`), **128 `RAM64X1S`** (`9.88×` fewer LUTRAMs), **3,755 FFs / 0 latches**.
- **Verilator 5.054 (`PipedTileCore` `firtool` SV + Direct SV)**: **64/64 runs PASS** (32/32 per flow; `tileGemm_4x4_wmma` & `bf16_gemm_4x4_wmma` = `86 cyc` @ 1c / `134 cyc` @ 50c DRAM; **17.37× GEMM speedup**, **3.27× SIMT latency hiding**, **1.58× warp-specialized overlap**).
- **Verilator 5.054 (`LambdaGPUCoreAXI4_firtool.sv`)**: **10/10 AXI4 128-bit GPU runs PASS** (`vecAdd`, `tileGemm_4x4_wmma`, `bf16_gemm_4x4_wmma`, `fused_flash_attn_4x4`, `tiledGemm_4x16x4_2warp_spec` × `{1c, 50c DRAM}`) under live staggered backpressure with **0 ARM AXI4 `HAssert` violations**!
- **Verilator 5.054 (`LambdaMesh2x2_firtool.sv`)**: PASS at 1c (`137` wall cyc) & 50c (`185` wall cyc), `256` MMA MACs, 2 Tile NoC hops, 0 spilled DRAM bytes.
- **Formal Audits**: **33 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 injected GPU bugs rejected** (`bug_injection_test.sh`).

---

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
