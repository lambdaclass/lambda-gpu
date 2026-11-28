# `lambda-gpu` (λ-GPU) v2.5

**A from-scratch, zero-CPU-compromise, formally verified 4-Core 64-bit Tile-Dataflow + SIMT Compute GPU SoC (`λISA-64`) with a 6-Stage `PipedTileCore`, 3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core, True Mixed-Precision Online-Softmax FlashAttention-2 (Zero-DSP `V_BF16_EXP2`/`V_BF16_RCP` + Shared-DSP `V_BF16_MUL` at ZERO extra DSPs!), Z3-Verified ARM AMBA AXI4 + AXI4-Lite Interconnect, GPU RTL Z3 BMC + Unbounded $k$-Induction, Yosys Pure-I/O Miter Backend LEC, CIRCT `arcilator` LLVM IR Flow, GitHub Actions CI, and 54.15 MHz Real Post-Route Lattice ECP5-85F Timing — built in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) v0.10 (ZERO Sparkle, ZERO `sorry`, 52 Lean 4 theorems + 10/10 Z3 CEC/BMC/k-Ind + 4/4 Yosys LEC + Verilator + Yosys + `nextpnr-ecp5` verified).**

---

## Architectural & Soundness Highlights (v2.5)

- **100% Native 64-bit GPU ISA (`λISA-64`)** — Zero RISC-V/CPU compromise: 4-bit SASS async barrier `waitMask`, 2-bit `depBar`, 3-bit lane predication, unified operands, `V_MAC`, `V_DP4A`, `V_SHFL`, RDNA `S_AND_SAVEEXEC`/`XOR`/`OR`, full **Softmax FlashAttention-2 ML Vector Ops (`V_BF16_RELU`, `V_BF16_MAX`, `V_FP32_TO_BF16`, `V_BF16_TO_FP32`, `V_FP32_MAX`, `V_BF16_EXP2`, `V_BF16_RCP`, `V_BF16_ADD`, `V_BF16_SUB`, `V_BF16_MUL`)**, `DMA_PUSH`, `W_MMA_I8`, **`W_MMA_BF16`**, **`W_MMA_BF16_F32`**, `T_CLEAR`, `T_MOV`, and **`TILE_SEND`**.
- **6-Stage `PipedTileCore` + 3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core + Zero-DSP Softmax Unit** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - **6-Stage Pipeline** (`IF → ID/RF → OP [Resolve] → EX0 [Pure FF→DSP Mul] → EX1 [Zero-Mul ALU+Softmax+SMEM+Engines] → WB`) delivers **`54.15 MHz`** real post-route ECP5-85F-8 `Fmax` (`6.78 ns` logic + `11.69 ns` routing)!
  - **Two Proved DSP-Sharing Theorems (`bf16MulToFp32_hi16_eq_bf16Mul` & `bf16MulFromProd_eq_bf16Mul`)**: proved via `bv_decide` across all $2^{32}$ inputs — ONE shared 4-wide matrix multiplier array powers BOTH `W_MMA_BF16` and `W_MMA_BF16_F32`, AND Stage EX0's existing integer lane multipliers power `V_BF16_MUL`, keeping **ZERO extra DSPs** (**48 `DSP48E1`** / **48 `MULT18X18D`**)!
  - **Zero-DSP Hardware Softmax Transcendentals**: `V_BF16_EXP2` (Q6.7 shift + 16-entry concave correction LUT, proved non-negative over all 65,536 inputs) and `V_BF16_RCP` (exact power-of-2 + 32-entry LUT) run in Stage EX1 with zero multipliers.
  - **15 true Xilinx Block RAMs** (`1 × RAMB36E1` + `14 × RAMB18E1`) via `lambda-hdl`'s explicit `MemKind.syncBRAM` (**9.88× fewer LUTRAMs** than Sparkle v1).
- **Full SoC-Ready 4-Core GPU (`LambdaMesh2x2SoC`)** ([Mesh2x2SoC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2SoC.lean)):
  - Preserves **10 true hierarchical submodules** through **CIRCT `firtool 1.163.0`** AND compiles cleanly to **CIRCT `arcilator` LLVM IR** (`26,123` lines for the full 4-core SoC, `8,612` lines for `PipedTileCore`): `4 × PipedTileCore` + Direct 4×4 Hardware Tile NoC + `4 × SplitToAXI4Bridge` + `1 × AXI4Mux4` (unified 128-bit ARM AXI4 DRAM Master) + `1 × AXI4LiteCSR` (32-bit ARM AXI4-Lite Host Control & Telemetry CSRs with auto-generated `gen/gpu_soc_csr.h`).
  - **55 live RTL `HAssert` invariants** checked simultaneously during Verilator simulation!
- **Closed-Loop End-to-End Formal Soundness (Zero Unverified Gaps)**:
  - **52 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 injected GPU bugs rejected** at compile time ([bug_injection_test.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/bug_injection_test.sh)).
  - **Live Z3 Combinational Equivalence Checking (`make cec`)**: **8/8 positive CEC proofs `unsat`** + **1/1 non-vacuity mutant `sat`**.
  - **Live RTL-Level Z3 BMC + Unbounded $k$-Induction (`make bmc`)** ([ScoreboardBMC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ScoreboardBMC.lean)): proves all 7 `TQUEUE` + `W_MMA` invariants of `TileScoreboardCtrl` **UNSAT** for 16-cycle BMC AND **for all time $t \in [0, \infty)$** via Unbounded $k$-Induction + **1/1 overflow mutant `sat`**!
  - **GPU End-to-End Backend LEC (`make lec`)**: proves **`Direct SV ≡ CIRCT firtool SV`** via Yosys 8-cycle pure-I/O miter SAT across **4/4 GPU controller & SoC interconnect modules** (`TileScoreboardCtrl`, `SplitToAXI4Bridge`, `AXI4Mux4`, `AXI4LiteCSR`) + **1/1 non-vacuity mutant REJECTED**!

---

## Verified Benchmark, SoC, PPA & Real Post-Route Timing Results (v2.5)

### 1. Verilator 5.054 Bit-for-Bit Verification — `PipedTileCore` (`76/76` PASS across `firtool` & Direct SV)
All **19 kernels × {1-cycle DRAM, 50-cycle DRAM} × {CIRCT `firtool` SV, Direct SV} = 76/76 runs PASS** bit-for-bit against Lean's pure Golden oracle ([Golden.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Golden.lean)):

- **`flash_softmax_attn_4x4`** (True Mixed-Precision Online-Softmax FlashAttention-2): **`536 cyc`** @ 1c / **`632 cyc`** @ 50c DRAM (`128` mixed-precision MACs, `W_MMA_BF16_F32` → `V_SHFL`/`V_BF16_MAX`/`V_BF16_SUB`/`V_BF16_EXP2`/`V_BF16_ADD`/`V_BF16_RCP`/`V_BF16_MUL` → `W_MMA_BF16_F32`), independent IEEE-754 `float64` accuracy **`max|rowSum(P) - 1| = 0.0159`**, **`max|O_hw - O_f64| = 0.0290` (`1.65%` rel)**!
- **`tileGemm_4x4_wmma`** (50c DRAM): **`166 cyc`** vs. `matMul_4x4_simt` (`2,692 cyc`) → **`16.22×` faster**
- **`bf16_gemm_4x4_wmma`** & **`bf16_f32_gemm_4x4`** (50c DRAM): **`166 cyc`** (`118 cyc` @ 1c DRAM, bit-exact native 3-stage `W_MMA_BF16` & `W_MMA_BF16_F32`)
- **`bf16_fused_attn_4x4`** (50c DRAM): **`344 cyc`** (`248 cyc` @ 1c DRAM, 128 BF16 MACs)
- **`latHide_4warp_16w`** (50c DRAM): **`223 cyc`** vs. `latHide_1warp_16w` (`688 cyc`) → **`3.09×` SIMT latency hiding**
- **`tiledGemm_4x16x4_2warp_spec`** (50c DRAM): **`321 cyc`** vs. 1-warp (`504 cyc`) → **`1.57×` double-buffered overlap**

### 2. Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`) — AXI4-Lite Host CSRs + Unified 128-Bit AXI4 DRAM
Heterogeneous multi-head 4-core workload (`Core 0: Q×Kᵀ --NoC--> Core 1: S×V --NoC--> Core 2: O×W_O → DRAM` + concurrent **`Core 3: Live Online-Softmax FlashAttention-2 (BF16 → FP32)`**) driven purely via **ARM AXI4-Lite CSRs** over a **single shared 128-bit AXI4 DRAM bus** with live staggered backpressure:
- **1-Cycle DRAM**: `628` wall cyc | CSR `mma=320`, `ret=110` | `AXI4 AR=32, AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM bytes spilled for `S` & `O`!)** | **0/55 `HAssert` violations** | **PASS**
- **50-Cycle DRAM**: `727` wall cyc | CSR `mma=320`, `ret=110` | `AXI4 AR=32, AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM bytes spilled!)** | **0/55 `HAssert` violations** | **PASS**

### 3. Yosys Xilinx 7-Series PPA & Real Post-Route Lattice ECP5-85F Timing

| Metric | Sparkle v1 Unpipelined `lambdaTileCore` | `lambda-hdl` v2.2 (4-Stage) | **`lambda-hdl` v2.5 (6-Stage + FP32 MMA + Softmax)** | Delta vs. v1 |
|---|---:|---:|---:|---:|
| **Xilinx 7-Series LCs (`synth_xilinx -family xc7`)** | 8,867 | 8,873 | **11,501** | Adds FP32 Tensor Core + Full Softmax ML ALU |
| **Xilinx `DSP48E1` Slices** | 112 | 48 | **48** | **`2.33×` fewer DSPs (0 extra for FP32 + Softmax!)** |
| **True Xilinx Block RAMs** | **0** | 15 | **`15` (`1 RAMB36E1` + `14 RAMB18E1`)** | **Real BRAMs for IMEM, SGPR, VGPR** |
| **Distributed LUTRAMs** | 1,264 | 128 | **128 (`RAM64X1S`)** | **`9.88×` fewer LUTRAMs** |
| **Flip-Flops / Latches** | 1,543 / 0 | 3,755 / 0 | **5,474 / 0** | **0 latches** |
| **Yosys `ABC9` Pre-Map AIG Depth (`lev`, avg)** | 107 (avg 11.15) | 52 (avg 3.43) | **45 (avg 2.64)** | **`2.38×` peak / `4.22×` avg shallower!** |
| **Yosys `ABC9` Mapped LUT Depth (`lev`, avg)** | 27 (avg 3.33) | 20 (avg 1.69) | **17 (avg 1.48)** | **`1.59×` peak / `2.25×` avg shallower!** |
| **Real Post-Route FPGA `Fmax` (`nextpnr-ecp5`, ECP5-85F-8)** | — | 44.96 MHz (`10.36ns` logic) | **`54.15 MHz`** (**`6.78ns` logic** + `11.69ns` route; `26%` LUT4, `7%` FF) | **+20.4% real silicon `Fmax`, 35% less logic delay!** |

---

## Quick Start

```bash
nix develop
make all          # Build Lean + 52 proofs + static check + FIRRTL/SV + CIRCT firtool + Verilator (Core + Mesh + AXI4 Core + Full 4-Core SoC) + 8/8 Z3 CEC + RTL Z3 BMC/k-Ind + 4/4 Yosys LEC + CIRCT arcilator + Axiom Audit + 5/5 Bug-Injection Audit
make yosys        # Run Yosys Xilinx 7-series PPA & ABC9 timing comparison (Sparkle v1 vs lambda-hdl v2.5)
make pnr          # Run real Lattice ECP5-85F Place-and-Route timing via yosys + nextpnr-ecp5
```
