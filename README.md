# `lambda-gpu` (λ-GPU) v2.3

**A from-scratch, zero-CPU-compromise, formally verified 4-Core 64-bit Tile-Dataflow + SIMT Compute GPU SoC (`λISA-64`) with a 6-Stage `PipedTileCore`, 3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core (at ZERO extra DSPs!), Native BF16 Fused Attention, Z3-Verified ARM AMBA AXI4 + AXI4-Lite Interconnect, CIRCT `arcilator` LLVM IR Flow, and 53.67 MHz Real Post-Route Lattice ECP5-85F Timing — built in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) v0.9 (ZERO Sparkle, ZERO `sorry`, 45 Lean 4 theorems + 5/5 Z3 CEC + Verilator + Yosys + `nextpnr-ecp5` verified).**

---

## Architectural & Soundness Highlights (v2.3)

- **100% Native 64-bit GPU ISA (`λISA-64`)** — Zero RISC-V/CPU compromise: 4-bit SASS async barrier `waitMask`, 2-bit `depBar`, 3-bit lane predication, unified operands, `V_MAC`, `V_DP4A`, `V_SHFL`, RDNA `S_AND_SAVEEXEC`/`XOR`/`OR`, **`V_BF16_RELU`**, **`V_BF16_MAX`**, `DMA_PUSH`, `W_MMA_I8`, **`W_MMA_BF16`**, **`W_MMA_BF16_F32`**, `T_CLEAR`, `T_MOV`, and **`TILE_SEND`**.
- **6-Stage `PipedTileCore` + 3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - **6-Stage Pipeline** (`IF → ID/RF → OP [Resolve] → EX0 [Pure FF→DSP Mul] → EX1 [Zero-Mul ALU+SMEM+Engines] → WB`) cuts real post-route ECP5-85F logic delay by **35%** (`10.36 ns → 6.76 ns`), boosting real post-route `Fmax` to **`53.67 MHz`** (+19.4% over v2.2)!
  - **Hardware-Sharing Theorem (`bf16MulToFp32_hi16_eq_bf16Mul`)**: proved via `bv_decide` across all $2^{32}$ inputs that `bf16MulToFp32Spec[31:16] == bf16MulSpec`, letting ONE shared 4-wide multiplier array power BOTH `W_MMA_BF16` and `W_MMA_BF16_F32` at **ZERO extra DSPs** (still **48 `DSP48E1`** / **48 `MULT18X18D`**)!
  - **3-Stage Zero-RAW Matrix Engine** (`K`-outer / `Row`-inner, 4-cycle row distance): `M0` (shared widening multiply) → `M1` (FP32 align + 25b add/sub) → `M2` (balanced log-depth 24-bit `clz24Expr` + normalize + pack → `tmem0`).
  - **15 true Xilinx Block RAMs** (`1 × RAMB36E1` + `14 × RAMB18E1`) via `lambda-hdl`'s explicit `MemKind.syncBRAM` (**9.88× fewer LUTRAMs** than Sparkle v1).
- **Full SoC-Ready 4-Core GPU (`LambdaMesh2x2SoC`)** ([Mesh2x2SoC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2SoC.lean)):
  - Preserves **10 true hierarchical submodules** through **CIRCT `firtool 1.163.0`** AND compiles cleanly to **CIRCT `arcilator` LLVM IR** (`25,362` lines for the full 4-core SoC, `7,935` lines for `PipedTileCore`): `4 × PipedTileCore` + Direct 4×4 Hardware Tile NoC + `4 × SplitToAXI4Bridge` + `1 × AXI4Mux4` (unified 128-bit ARM AXI4 DRAM Master with proved lossless `8b → 10b` ID widening) + `1 × AXI4LiteCSR` (32-bit ARM AXI4-Lite Host Control & Telemetry CSRs with auto-generated `gen/gpu_soc_csr.h`).
  - **55 live RTL `HAssert` invariants** checked simultaneously during Verilator simulation!
- **Closed-Loop End-to-End Formal Soundness (Zero Unverified Gaps)**:
  - **45 zero-`sorry` Lean 4 theorems** (`Audit.lean`) — including 7 small-step operational Hoare lemmas on `Golden.stepWarp` (`CompilerProofs.lean`), `saluFromMulExpr_eval_eq_spec`, `valuFromMulExpr_eval_eq_spec`, `bf16MulToFp32_hi16_eq_bf16Mul`, `fp32AddExpr_eval_eq_spec` — + **5/5 injected GPU bugs rejected** at compile time ([bug_injection_test.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/bug_injection_test.sh)).
  - **Live Z3 Combinational Equivalence Checking (`make cec`)**: **5/5 positive CEC proofs `unsat`** — proving `bf16MulWire ≡ bf16MulSpec` ($2^{32}$), `bf16AddWire ≡ bf16AddSpec` ($2^{32}$), `bf16MulToFp32Wire ≡ bf16MulToFp32Spec` ($2^{32}$), **`fp32AddStage1Wire → fp32AddStage2Wire ≡ fp32AddSpec` (all $2^{64}$ inputs!)**, and `valuExpr ≡ valuExpr.opt` — plus **1/1 non-vacuity mutant `sat`**!

---

## Verified Benchmark, SoC, PPA & Real Post-Route Timing Results (v2.3)

### 1. Verilator 5.054 Bit-for-Bit Verification — `PipedTileCore` (`72/72` PASS across `firtool` & Direct SV)
All **18 kernels × {1-cycle DRAM, 50-cycle DRAM} × {CIRCT `firtool` SV, Direct SV} = 72/72 runs PASS** bit-for-bit against Lean's pure Golden oracle ([Golden.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Golden.lean)):

- **`tileGemm_4x4_wmma`** (50c DRAM): **`166 cyc`** vs. `matMul_4x4_simt` (`2,692 cyc`) → **`16.22×` faster**
- **`bf16_gemm_4x4_wmma`** (50c DRAM): **`166 cyc`** (bit-exact native 3-stage `W_MMA_BF16`)
- **`bf16_f32_gemm_4x4`** (50c DRAM): **`166 cyc`** (`118 cyc` @ 1c DRAM, bit-exact mixed-precision `BF16 × BF16 → FP32` Tensor Core!)
- **`bf16_fused_attn_4x4`** (50c DRAM): **`344 cyc`** (`248 cyc` @ 1c DRAM, 128 BF16 MACs, `Q×Kᵀ → V_BF16_RELU → ×V`)
- **`latHide_4warp_16w`** (50c DRAM): **`223 cyc`** vs. `latHide_1warp_16w` (`688 cyc`) → **`3.09×` SIMT latency hiding**
- **`tiledGemm_4x16x4_2warp_spec`** (50c DRAM): **`321 cyc`** vs. 1-warp (`504 cyc`) → **`1.57×` double-buffered overlap**

### 2. Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`) — AXI4-Lite Host CSRs + Unified 128-Bit AXI4 DRAM
Heterogeneous 4-core workload (`Core 0: Q×Kᵀ --NoC--> Core 1: S×V --NoC--> Core 2: O×W_O → DRAM` + concurrent `Core 3: BF16 GEMM`) driven purely via **ARM AXI4-Lite CSRs** over a **single shared 128-bit AXI4 DRAM bus** with live staggered backpressure:
- **1-Cycle DRAM**: `254` wall cyc | CSR `mma=256`, `ret=44` | `AXI4 AR=24, AW=8, W=8, B=8` | **`CoreWr=[0,0,4,4]` (0 DRAM bytes spilled for `S` & `O`!)** | **0/55 `HAssert` violations** | **PASS**
- **50-Cycle DRAM**: `309` wall cyc | CSR `mma=256`, `ret=44` | `AXI4 AR=24, AW=8, W=8, B=8` | **`CoreWr=[0,0,4,4]` (0 DRAM bytes spilled!)** | **0/55 `HAssert` violations** | **PASS**

### 3. Yosys Xilinx 7-Series PPA & Real Post-Route Lattice ECP5-85F Timing

| Metric | Sparkle v1 Unpipelined `lambdaTileCore` | `lambda-hdl` v2.2 (4-Stage) | **`lambda-hdl` v2.3 (6-Stage + 3-Stage FP32 MMA)** | Delta vs. v1 |
|---|---:|---:|---:|---:|
| **Xilinx 7-Series LCs (`synth_xilinx -family xc7`)** | 8,867 | 8,873 | **10,346** | Adds full 23b FP32 Tensor Core + 6-stage pipe |
| **Xilinx `DSP48E1` Slices** | 112 | 48 | **48** | **`2.33×` fewer DSPs (0 extra for FP32!)** |
| **True Xilinx Block RAMs** | **0** | 15 | **`15` (`1 RAMB36E1` + `14 RAMB18E1`)** | **Real BRAMs for IMEM, SGPR, VGPR** |
| **Distributed LUTRAMs** | 1,264 | 128 | **128 (`RAM64X1S`)** | **`9.88×` fewer LUTRAMs** |
| **Flip-Flops / Latches** | 1,543 / 0 | 3,755 / 0 | **5,474 / 0** | **0 latches** |
| **Yosys `ABC9` Pre-Map AIG Depth (`lev`, avg)** | 107 (avg 11.15) | 52 (avg 3.43) | **44 (avg 2.81)** | **`2.43×` peak / `3.97×` avg shallower!** |
| **Yosys `ABC9` Mapped LUT Depth (`lev`, avg)** | 27 (avg 3.33) | 20 (avg 1.69) | **16 (avg 1.65)** | **`1.69×` peak / `2.02×` avg shallower!** |
| **Real Post-Route FPGA `Fmax` (`nextpnr-ecp5`, ECP5-85F-8)** | — | 44.96 MHz (`10.36ns` logic) | **`53.67 MHz`** (**`6.76ns` logic** + `11.87ns` route; `22%` LUT4, `7%` FF) | **+19.4% real silicon `Fmax`, 35% less logic delay!** |

---

## Quick Start

```bash
nix develop
make all          # Build Lean + 45 proofs + static check + FIRRTL/SV + CIRCT firtool + Verilator (Core + Mesh + AXI4 Core + Full 4-Core SoC) + 5/5 Z3 CEC + CIRCT arcilator + Axiom Audit + 5/5 Bug-Injection Audit
make yosys        # Run Yosys Xilinx 7-series PPA & ABC9 timing comparison (Sparkle v1 vs lambda-hdl v2.3)
make pnr          # Run real Lattice ECP5-85F Place-and-Route timing via yosys + nextpnr-ecp5
```
