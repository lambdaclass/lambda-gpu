# `lambda-gpu` (λ-GPU) v2.2

**A from-scratch, zero-CPU-compromise, formally verified 4-Core 64-bit Tile-Dataflow + SIMT Compute GPU SoC (`λISA-64`) with a 2-Stage Pipelined BF16 Matrix Engine, Native BF16 Fused Attention, Z3-Verified ARM AMBA AXI4 + AXI4-Lite Interconnect, and Real Post-Route FPGA Place-and-Route Timing — built in Lean 4 on [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) v0.7 (ZERO Sparkle, ZERO `sorry`, CIRCT `firtool` + Verilator + Z3 CEC + Yosys + `nextpnr-ecp5` verified).**

---

## Architectural & Soundness Highlights (v2.2)

- **100% Native 64-bit GPU ISA (`λISA-64`)** — Zero RISC-V/CPU compromise: 4-bit SASS async barrier `waitMask`, 2-bit `depBar`, 3-bit lane predication, unified operands, `V_MAC`, `V_DP4A`, `V_SHFL`, RDNA `S_AND_SAVEEXEC`/`XOR`/`OR`, **`V_BF16_RELU`**, **`V_BF16_MAX`**, `DMA_PUSH`, `W_MMA_I8`, **`W_MMA_BF16`**, `T_CLEAR`, `T_MOV`, and **`TILE_SEND`**.
- **4-Stage Pipelined `PipedTileCore` + 2-Stage Pipelined `W_MMA_BF16`** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - `K`-outer / `Row`-inner 2-stage matrix pipeline (`M0` multiply → `mma_p_*` → `M1` accumulate) with zero RAW hazards and bit-exact BF16 accumulation — slashing Yosys Xilinx `ABC9` mapped depth **`levB` from `35` (Sparkle v1) → `29` (v2.0) → `21` (v2.2)**!
  - **15 true Xilinx Block RAMs** (`1 × RAMB36E1` + `14 × RAMB18E1`) via `lambda-hdl`'s explicit `MemKind.syncBRAM` (**9.88× fewer LUTRAMs** than Sparkle v1).
- **Full SoC-Ready 4-Core GPU (`LambdaMesh2x2SoC`)** ([Mesh2x2SoC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2SoC.lean)):
  - Preserves **10 true hierarchical submodules** through **CIRCT `firtool 1.163.0`**: `4 × PipedTileCore` + Direct 4×4 Hardware Tile NoC + `4 × SplitToAXI4Bridge` + `1 × AXI4Mux4` (unified 128-bit ARM AXI4 DRAM Master with proved lossless `8b → 10b` ID widening) + `1 × AXI4LiteCSR` (32-bit ARM AXI4-Lite Host Control & Telemetry CSRs with auto-generated `gen/gpu_soc_csr.h`).
  - **55 live RTL `HAssert` invariants** checked simultaneously during Verilator simulation!
- **Closed-Loop End-to-End Formal Soundness (Zero Unverified Gaps)**:
  - **33 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 injected GPU bugs rejected** at compile time ([bug_injection_test.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/bug_injection_test.sh)).
  - **Live Z3 Combinational Equivalence Checking (`make cec`)**: proves **`bf16MulWire ≡ bf16MulExpr ≡ bf16MulSpec`** and **`bf16AddWire ≡ bf16AddExpr ≡ bf16AddSpec`** across **all $2^{32}$ inputs (`unsat`)** — closing the wire-DAG ↔ Lean-spec gap completely — plus non-vacuity mutant check (`Mutant_CEC_BF16Mul_bug` → **`sat`**)!

---

## Verified Benchmark, SoC, PPA & Real Post-Route Timing Results (v2.2)

### 1. Verilator 5.054 Bit-for-Bit Verification — `PipedTileCore` (`68/68` PASS across `firtool` & Direct SV)
All **17 kernels × {1-cycle DRAM, 50-cycle DRAM} × {CIRCT `firtool` SV, Direct SV} = 68/68 runs PASS** bit-for-bit against Lean's pure Golden oracle ([Golden.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Golden.lean)):

- **`tileGemm_4x4_wmma`** (50c DRAM): **`134 cyc`** vs. `matMul_4x4_simt` (`2,328 cyc`) → **`17.37×` faster**
- **`bf16_gemm_4x4_wmma`** (50c DRAM): **`134 cyc`** (bit-exact native 2-stage `W_MMA_BF16`)
- **`bf16_fused_attn_4x4`** (50c DRAM): **`276 cyc`** (`180 cyc` @ 1c DRAM, 128 BF16 MACs, `Q×Kᵀ → V_BF16_RELU → ×V`)
- **`latHide_4warp_16w`** (50c DRAM): **`181 cyc`** vs. `latHide_1warp_16w` (`592 cyc`) → **`3.27×` SIMT latency hiding**
- **`tiledGemm_4x16x4_2warp_spec`** (50c DRAM): **`259 cyc`** vs. 1-warp (`408 cyc`) → **`1.58×` double-buffered overlap**

### 2. Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`) — AXI4-Lite Host CSRs + Unified 128-Bit AXI4 DRAM
Heterogeneous 4-core workload (`Core 0: Q×Kᵀ --NoC--> Core 1: S×V --NoC--> Core 2: O×W_O → DRAM` + concurrent `Core 3: BF16 GEMM`) driven purely via **ARM AXI4-Lite CSRs** over a **single shared 128-bit AXI4 DRAM bus** with live staggered backpressure:
- **1-Cycle DRAM**: `221` wall cyc | CSR `mma=256`, `ret=44` | `AXI4 AR=24, AW=8, W=8, B=8` | **`CoreWr=[0,0,4,4]` (0 DRAM bytes spilled for `S` & `O`!)** | **0/55 `HAssert` violations** | **PASS**
- **50-Cycle DRAM**: `276` wall cyc | CSR `mma=256`, `ret=44` | `AXI4 AR=24, AW=8, W=8, B=8` | **`CoreWr=[0,0,4,4]` (0 DRAM bytes spilled!)** | **0/55 `HAssert` violations** | **PASS**

### 3. Yosys Xilinx 7-Series PPA & Real Post-Route Lattice ECP5-85F Timing

| Metric | Sparkle v1 Unpipelined `lambdaTileCore` | **`lambda-hdl` v2.2 4-Stage `PipedTileCore`** | Delta |
|---|---:|---:|---:|
| **Xilinx 7-Series LCs (`synth_xilinx -family xc7`)** | 8,867 | **8,873** | Parity (while adding 4-stage pipe + 2-stage BF16 + NoC + 128b DRAM!) |
| **Xilinx `DSP48E1` Slices** | 112 | **48** | **`2.33×` fewer DSPs** |
| **True Xilinx Block RAMs** | **0** | **`15` (`1 RAMB36E1` + `14 RAMB18E1`)** | **Real BRAMs for IMEM, SGPR, VGPR** |
| **Distributed LUTRAMs** | 1,264 (`RAM32M`/`RAM64M`) | **128 (`RAM64X1S`)** | **`9.88×` fewer LUTRAMs** |
| **Flip-Flops / Latches** | 1,543 / 0 | **3,755 / 0** | 0 latches |
| **Yosys `ABC9` Pre-Map AIG Depth (`lev`, avg)** | 107 (avg 11.15) | **52 (avg 3.43)** | **`2.06×` peak / `3.25×` avg shallower** |
| **Yosys `ABC9` Mapped Box Depth (`levB`)** | **35** | **21** (down from 29 in v2.0!) | **`1.67×` shallower box-aware critical path!** |
| **Real Post-Route FPGA `Fmax` (`nextpnr-ecp5`, ECP5-85F-8, 40nm)** | — | **`44.96 MHz`** (`10.36ns` logic + `11.89ns` routing; `20%` LUT4, `5%` FF) | **Real placed-and-routed silicon timing!** |

> **Honest Timing Note**: On 40nm 4-input-LUT Lattice ECP5-85F, `nextpnr-ecp5`'s real post-route critical path is `vgpr → MULT18X18D (32-bit V_MAC) → s3_v2` (`22.24 ns` = `44.96 MHz`), matching `LambdaHDL.Estimate.reportPPA`'s prediction (`rule_ex_advance -> s3_v0..3`). Registering the Stage 2 `V_MUL`/`V_MAC` multiplier cut is a direct next lever to push ECP5 routed `Fmax` above 75 MHz.

---

## Quick Start

```bash
nix develop
make all          # Build Lean + 33 proofs + static check + FIRRTL/SV + CIRCT firtool + Verilator (Core + Mesh + AXI4 Core + Full 4-Core SoC) + Z3 CEC + Axiom Audit + 5/5 Bug-Injection Audit
make yosys        # Run Yosys Xilinx 7-series PPA & ABC9 timing comparison (Sparkle v1 vs lambda-hdl v2.2)
make pnr          # Run real Lattice ECP5-85F Place-and-Route timing via yosys + nextpnr-ecp5
```
