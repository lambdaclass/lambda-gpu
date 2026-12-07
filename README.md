# `lambda-gpu` (λ-GPU) v2.8

A from-scratch, formally verified 4-core 64-bit tile-dataflow + SIMT compute GPU SoC with its own ISA (`λISA-64`), written in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) v0.18.

- **Core**: 6-stage `PipedTileCore` with a 4-stage mixed-precision `BF16 × BF16 → FP32` tensor core and a Z3-verified `TileScoreboardCtrl` submodule (`u_sb`).
- **SoC**: 2×2 mesh of cores over a hardware tile NoC, a 128-bit ARM AXI4 DRAM master with 4-beat (`ARLEN=3`) bursts, and AXI4-Lite host CSRs.
- **Workloads**: 20 kernels including INT8/BF16 WMMA GEMM and single- and multi-block online-softmax FlashAttention-2.
- **Verification**: 57 audited Lean theorems (zero `sorry`), including end-to-end compiler correctness for 4×4 GEMM over all inputs; Z3 CEC/BMC/k-induction; Yosys LEC of the direct vs. CIRCT backends; three-way bit-exact simulation (Lean golden model, Verilator, CIRCT `arcilator`).
- **Timing**: 69.88 MHz post-route on a Lattice ECP5-85F (`nextpnr-ecp5`).

## Quick start

```bash
nix develop
make all                              # proofs, codegen, firtool, Verilator, Z3, LEC, arcilator, audit, bug injection
make verilator-direct                 # Verilator on the direct (non-firtool) SV backend
lake exe lambda-gpu-gemm-refinement   # 32-schedule variable-latency GEMM refinement
make arcilator-bench                  # arcilator vs. Verilator throughput
make yosys                            # Yosys Xilinx 7-series PPA
make pnr                              # ECP5-85F place & route
```

`lambda-hdl` is fetched by Lake at the revision pinned in [`lake-manifest.json`](lake-manifest.json).

## Architecture

- **ISA (`λISA-64`)** ([ISA.lean](LambdaGPU/Spec/ISA.lean)): native 64-bit GPU ISA, not RISC-V based. SASS-style async barrier `waitMask` and `depBar`, 3-bit lane predication, RDNA-style `S_AND_SAVEEXEC`/`XOR`/`OR`, `V_MAC`, `V_DP4A`, `V_SHFL`, BF16/FP32 vector ops for softmax (`V_BF16_EXP2`, `V_BF16_RCP`, `V_BF16_MAX`, `V_FP32_MAX`, conversions, add/sub/mul/relu), `DMA_PUSH`, `W_MMA_I8`, `W_MMA_BF16`, `W_MMA_BF16_F32`, `T_CLEAR`, `T_MOV`, `TILE_SEND`.
- **`PipedTileCore`** ([PipedTileCore.lean](LambdaGPU/HDL/PipedTileCore.lean), [BF16.lean](LambdaGPU/HDL/BF16.lean)):
  - 6-stage pipeline with an EX0/EX1 split of `bf16Add`, plus EX0 precompute of `EXP2`, `RCP` and effective addresses.
  - 4-stage matrix engine: `M0A` (TQUEUE mux) → `M0B` (`MULT18X18D`) → `M1` (dual-path align + add) → `M2` (CLZ + normalize + writeback).
  - It instantiates the same `TileScoreboardCtrl` that Z3 verifies (`submod "u_sb"`), so there is no model-extraction gap for TQUEUE/MMA occupancy control.
  - DSP sharing: `bf16MulToFp32_hi16_eq_bf16Mul` and `bf16MulFromProd_eq_bf16Mul` prove that one multiplier array serves both `W_MMA_BF16` and `W_MMA_BF16_F32`, and that the EX0 integer lane multipliers serve `V_BF16_MUL`. As a result FP32 and softmax add no DSPs (48 total).
- **4-core SoC** ([Mesh2x2SoC.lean](LambdaGPU/HDL/Mesh2x2SoC.lean)):
  - 4 × (`PipedTileCore` + `u_sb`), a direct 4×4 tile NoC, 4 × `SplitToAXI4Bridge`, `AXI4Mux4` and `AXI4LiteCSR`. It also generates the host header `gen/gpu_soc_csr.h`.
  - The hierarchy survives CIRCT `firtool`, and the design compiles to `arcilator` LLVM IR.
  - Live `HAssert` protocol and occupancy invariants are checked during Verilator simulation.

## Verification

| Check | Command | Result |
|---|---|---|
| Lean proofs + axiom audit | `make proofs audit` | 57 theorems, no `sorryAx` |
| Bug injection | `make bug-inject` | 5/5 injected bugs rejected |
| Z3 CEC / RTL BMC / k-induction | `make cec bmc` | 10/10 `unsat`, 2/2 mutants `sat` |
| Backend LEC (direct SV ≡ firtool SV) | `make lec` | 4/4 modules equivalent, 1/1 mutant rejected |
| Verilator, firtool + direct SV | `make verilator verilator-direct` | 80/80 kernel runs bit-exact vs. Lean golden |
| CIRCT `arcilator` | `make arcilator` | 40/40 kernel runs bit-exact |
| AXI4 core with backpressure | `make verilator` | 10/10 runs, 0 `HAssert` violations |
| 4-core SoC | `make verilator` | 1c and 50c DRAM pass, 0 DRAM spill for `S`/`O`, 0 `HAssert` violations |
| GEMM refinement | `lake exe lambda-gpu-gemm-refinement` | 32/32 memory schedules match the ISA |

Notable theorems:
- **`compileGemm4x4_end_to_end_spec`**: the compiled 16-step GEMM program computes the 4×4 matrix product for all 2^1024 inputs.
- **`writes_of_matchesISA`** ([GemmRefinement.lean](LambdaGPU/Examples/GemmRefinement.lean)): lifts each passing HDL run, under any DMA latency and backpressure schedule, to the mathematical product.

**Trusted base.** The audit reports only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`) plus `bv_decide`'s native axioms. 13 theorems are proved with `bv_decide`, and Lean records 44 `…_native.bv_decide.ax_*` axioms for them; those rely on the SAT solver and LRAT checker being run natively, not checked by the Lean kernel. Affected: the BF16 multiply/DSP-sharing lemmas, EXEC divergence and predication, the barrier drain, and the round-robin scheduler proofs.

## Results

Cycle counts are from Verilator (`make verilator`) with 1-cycle / 50-cycle DRAM.

| Kernel | 1c | 50c | Note |
|---|---:|---:|---|
| `tileGemm_4x4_wmma` | 118 | 166 | 16.2× faster than `matMul_4x4_simt` (2,692) at 50c; 2 AXI4 `AR`s |
| `flash_softmax_attn_4x4` | 536 | 632 | 128 mixed-precision MACs; 1.65% rel. error vs. IEEE `float64` |
| `flash_online_attn_4x8` | 1,456 | 1,648 | 2 K/V blocks with online rescaling; 0.86% rel. error vs. `float64` |
| `latHide_4warp_16w` | 150 | 223 | 3.09× vs. 1 warp (688) at 50c |
| `tiledGemm_4x16x4_2warp_spec` | 269 | 321 | 1.57× vs. 1 warp (504) at 50c |

**4-core SoC**: a heterogeneous multi-head attention workload. Core 0 computes Q×Kᵀ, passes it over the NoC to core 1 (×V), which passes it to core 2 (×W_O → DRAM). Core 3 runs online-softmax FlashAttention-2 concurrently, and the host drives everything over AXI4-Lite.

| DRAM latency | Wall cycles | AXI4 AR / AW / W / B | Core writes |
|---|---:|---|---|
| 1 cycle | 573 | 8 / 12 / 12 / 12 | `[0,0,4,8]` |
| 50 cycles | 771 | 8 / 12 / 12 / 12 | `[0,0,4,8]` |

**Simulator throughput** (`make arcilator-bench`, 652,600 GPU cycles, measured at v2.7): `arcilator` + `clang++ -O3` runs at 2.527 MHz; Verilator 5.054 `-O3` at 2.507 MHz.

**PPA and timing** (`PipedTileCore` + `u_sb`, measured at v2.7):

| Metric | Sparkle v1 (unpipelined) | v2.2 (4-stage) | v2.5 (6-stage) | v2.7 |
|---|---:|---:|---:|---:|
| Xilinx 7-series LCs | 8,867 | 8,873 | 11,501 | 11,900 |
| `DSP48E1` | 112 | 48 | 48 | 48 |
| Block RAMs | 0 | 15 | 15 | 15 (1 × RAMB36E1 + 14 × RAMB18E1) |
| LUTRAMs | 1,264 | 128 | 128 | 128 |
| FFs / latches | 1,543 / 0 | 3,755 / 0 | 5,474 / 0 | 5,991 / 0 |
| ABC9 pre-map AIG depth (avg) | 107 (11.15) | 52 (3.43) | 45 (2.64) | 38 (2.35) |
| ABC9 mapped LUT depth (avg) | 27 (3.33) | 20 (1.69) | 17 (1.48) | 15 (1.35) |
| ECP5-85F post-route Fmax | — | 44.96 MHz | 54.15 MHz | 69.88 MHz |

At 69.88 MHz the critical path is 5.79 ns of logic plus 8.52 ns of routing. The design uses 27% of the ECP5's LUT4s, 8% of its FFs and 48/156 `MULT18X18D`.

See [CHANGELOG.md](CHANGELOG.md) for the full history.

## License

Original project material is available under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.
