# Changelog — `lambda-gpu` (λ-GPU)

All notable architectural milestones, verification runs, and PPA/timing results in `lambda-gpu` are logged here.

## [2.7.0] — 2026-11-28 (69.88 MHz Post-Route Lattice ECP5-85F Timing Closure, 4-Stage Tensor Core, Parallel-Speculative BF16/FP32 Arithmetic & Compiled CIRCT `arcilator` C++ Execution + Benchmark)

### Added
- **Real Post-Route Lattice ECP5-85F Timing Closure (`54.15 MHz → 69.88 MHz`, `+29.0%`!) & Xilinx `ABC9` Depth Reduction (`lev = 15, levB = 19`)** ([BF16.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/BF16.lean), [PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean), [pnr_ecp5.sh](file:///home/unbalancedparen/projects/lambda-gpu/scripts/pnr_ecp5.sh)):
  - Guided directly by `nextpnr-ecp5` routed critical path analysis across 3 measured iterations:
    1. **EX0/EX1 Split of Vector Softmax & EA Datapath**: Split `bf16AddWire` into 2-stage `bf16AddStage1Wire` (EX0) → `bf16AddStage2Wire` (EX1), moved zero-DSP `bf16Exp2Wire` & `bf16RcpWire` (shared 16-bit `s25_vspec{0..3}`) and 3-input effective address adders (`ex0_ea{0..3}`) into Stage EX0 at **zero extra pipeline cycles** and **zero extra DSPs**.
    2. **4-Stage Matrix Engine (`M0A [TQUEUE Mux] → M0B [Pure FF → MULT18X18D] → M1 [Align + Add/Sub] → M2 [CLZ + Norm + WB]`)**: Cut the 32-entry `tq0_mem`/`tq1_mem` mux cleanly before `MULT18X18D` (preserving 4-cycle row distance & zero RAW hazards) and split MMA `bf16Add` across `M1 → M2`.
    3. **Parallel-Speculative Exponent & Dual-Path FP32 Aligner**: Precomputed `eUnb0/1`, `uf0/1`, `ovf0/1` in parallel with `MULT18X18D` in `bf16MulToFp32Wire` & `bf16MulFromProdWire` (replacing 4 sequential 10-bit carry chains with a single 2:1 mux!), and added a dual-path aligner (`diffAB`/`diffBA` + `shB`/`shA` in parallel with 31-bit `aGeB`) in `fp32AddStage1Wire` — ALL proved **100% bit-exact (`unsat`)** across all $2^{32}$/$2^{64}$ inputs by Z3 CEC!
    4. Enabled timing-driven `--freq 80` in `scripts/pnr_ecp5.sh`.
- **Native Compiled CIRCT `arcilator` C++ Verification & Head-to-Head Throughput Benchmark (`make arcilator`, `make arcilator-bench`)** ([gen_arc_header.py](file:///home/unbalancedparen/projects/lambda-gpu/scripts/gen_arc_header.py), [tb_arcilator.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_arcilator.cpp), [tb_piped_core.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_piped_core.cpp), [Makefile](file:///home/unbalancedparen/projects/lambda-gpu/Makefile)):
  - Emits zero-overhead `ArcPipedTileCore` C++ bindings directly from `arcilator --state-file=gen/PipedTileCore_arc.json --no-runtime --emit-llvm`, compiles `PipedTileCore_arc_bench.ll` with `clang++ -O3`, and executes **ALL 40/40 λ-GPU kernel runs (20 kernels × `{1c, 50c DRAM}`)** bit-for-bit against Lean's Golden oracle — giving **3-way independent simulator cross-validation** (`Lean Golden ≡ Verilator 5.054 ≡ CIRCT arcilator LLVM IR`)!

### Verified (100% Bit-for-Bit Pass)
- **Real Post-Route FPGA Timing (`nextpnr-ecp5 --85k --package CABGA381 --speed 8 --freq 80`, 40nm Lattice ECP5)**:
  - **`Fmax = 69.88 MHz`** (**`5.79 ns` logic + `8.52 ns` routing = `14.31 ns`** — **`+29.0%` faster than v2.5's `54.15 MHz`**, **`+55.4%` faster than v2.2's `44.96 MHz`**!), **`48/156` `MULT18X18D` (`30%`, ZERO extra DSPs!)**, **`20/208` `DP16KD` (`9%`)**, **`22,708/83,640` LUT4s (`27%`)**, **`6,872/83,640` FFs (`8%`)**.
- **Yosys Xilinx 7-Series PPA & `ABC9` Timing (`PipedTileCore` + `TileScoreboardCtrl u_sb`)**:
  - **11,900 LCs**, **48 `DSP48E1`** (`2.33×` fewer than Sparkle v1, 0 extra DSPs!), **15 BRAMs**, **128 `RAM64X1S`**, **5,991 FFs / 0 latches**.
  - `ABC9` Pre-Map AIG depth **`38` (avg `2.35`)** (`2.82×` peak / **`4.74×` avg shallower** than Sparkle v1!), Mapped LUT depth **`lev = 15` (avg `1.35`), `levB = 19`** (`1.80×` peak / **`2.47×` avg shallower** than Sparkle v1!).
- **Compiled CIRCT `arcilator` C++ Execution & Head-to-Head Benchmark vs. Verilator 5.054 (`-O3`, 100× 20-Kernel Suite = 652,600 GPU Cycles)**:
  - **CIRCT `arcilator` (`clang++ -O3`)**: **40/40 PASS bit-for-bit** | **`652,600` cycles in `258.23 ms` → `2,527.2 kCycles/sec` (`2.527 MHz sim`)**
  - **Verilator 5.054 (`-O3`)**: **80/80 PASS bit-for-bit** | **`652,600` cycles in `260.36 ms` → `2,506.5 kCycles/sec` (`2.507 MHz sim`)**
- **Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`), AXI4 Core & Formal Stack**:
  - **4-Core SoC**: **`573` wall cyc @ 1c / `672` wall cyc @ 50c DRAM** | `AXI4 AR=8` (4× burst reduction), `AW=12, W=12, B=12` | `CoreWr=[0,0,4,8]` (0 DRAM spill) | **0/72 live `HAssert` violations** | **PASS**.
  - **55 zero-`sorry` Lean 4 theorems** (`Audit.lean`), **5/5 bug-injection rejections**, **10/10 Z3 CEC/BMC/k-Ind `unsat` + 2/2 mutants `sat`**, **4/4 Yosys pure-I/O miter LEC PASS + 1/1 mutant rejected**.

---

## [2.6.0] — 2026-11-28 (Direct Z3-Verified `TileScoreboardCtrl` Submodule Instantiation, Multi-Block Online FlashAttention-2 `4x8`, Universal End-to-End Compiler Proof & 4-Beat `ARLEN=3` AXI4 Bursts)

### Added
- **Direct Instantiation of Z3-Verified `TileScoreboardCtrl` (`u_sb`) inside `PipedTileCore` — Zero Model-Extraction Gap!** ([ScoreboardBMC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ScoreboardBMC.lean), [PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - Replaced `PipedTileCore`'s inline `tq0_*`/`tq1_*`/`mma_busy` scoreboard registers and control rules with a **true hierarchical `SubModInst` (`submod "u_sb" tileScoreboardCtrl`)** — the exact RTL submodule proved by Z3 16-cycle BMC + Unbounded $k$-Induction ($t \in [0, \infty)$) and Yosys pure-I/O Backend LEC!
  - Preserved hierarchically through CIRCT `firtool`, Yosys Xilinx synthesis (`TileScoreboardCtrl`: 51 cells / 17 `FDRE`), and `LambdaMesh2x2SoC` (now **14 hierarchical submodules** and **72 live RTL `HAssert` invariants** checked simultaneously in Verilator: `4×7` `TileScoreboardCtrl` + `4×8` `SplitToAXI4Bridge` + `8` `AXI4Mux4` + `4` `AXI4LiteCSR`!).
- **True Multi-Block Online-Rescaling FlashAttention-2 (`flash_online_attn_4x8`)** ([V2Kernels.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Kernels/V2Kernels.lean), [tb_piped_core.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_piped_core.cpp)):
  - Streams **2 distinct $4 \times 4$ K/V blocks** ($K_0, V_0$ and $K_1, V_1$, total sequence length $N = 8$, **256 mixed-precision `W_MMA_BF16_F32` MACs**), maintaining running per-row `(m_prev, l_prev, O_prev)` in SMEM and performing true online FlashAttention-2 rescaling ($\alpha = 2^{m_{\text{prev}} - m_{\text{new}}}$, $\beta = 2^{m_{\text{cur}} - m_{\text{new}}}$, $l_{\text{new}} = \alpha l_{\text{prev}} + \beta l_{\text{cur}}$, $O_{\text{new}} = (\alpha O_{\text{prev}} + \beta O_{\text{cur}}) / l_{\text{new}}$) using hardware `V_BF16_EXP2`, `V_BF16_RCP`, `V_BF16_MUL`, `V_BF16_ADD`/`SUB`, `V_BF16_MAX`, and `V_SHFL`!
  - Verified bit-exact against Lean's `Golden` oracle AND independently validated against IEEE-754 `float64` full $4 \times 8$ attention: **`max|O_hw - O_f64| = 0.0066` (`0.86%` relative error!)**.
- **Universal Zero-`sorry` End-to-End Multi-Step Compiler Correctness Theorem (`compileGemm4x4_end_to_end_spec`)** ([CompilerProofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/CompilerProofs.lean), [Audit.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/Audit.lean)):
  - Added `stepWarp_t_mov`, `stepWarp_stg`, and proved **`compileGemm4x4_end_to_end_spec`** **universally over ALL $2^{1024}$ possible 4×4 `BitVec 32` input matrices `A, B`**: assembling and executing all 16 instructions of `compileGemm4x4 0 16 32` terminates cleanly (`halted = true`, `cycles = 16`) and writes the exact mathematical product `C[r,c] = ∑_k A[r,k]*B[k,c]` into `gmem[32..47]`!
  - Total machine-checked zero-`sorry` Lean 4 theorems increased from **52 → 55** (`Audit.lean`).
- **True 4-Beat `ARLEN=3` 64-Byte ARM AXI4 Burst Reads for Contiguous `DMA_PUSH` Tiles** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean), [CoreAXI4.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/CoreAXI4.lean), [Mesh2x2SoC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/Mesh2x2SoC.lean), built on `lambda-hdl` v0.11):
  - Contiguous `DMA_PUSH` (`stride == 4`) issues a single 4-beat 64-byte `ARLEN=3` burst instead of 4 separate 16-byte single-beat `AR` requests — cutting AXI4 `AR` read handshakes by an **exact 4.0×** (`32 → 8` on the 4-core SoC; `8 → 2` on `tileGemm_4x4_wmma` / `bf16_gemm_4x4_wmma`; `16 → 4` on `fused_flash_attn_4x4`) and speeding up the full 4-core SoC by **55 wall cycles**!

### Verified (100% Bit-for-Bit Pass)
- **Single-Core `PipedTileCore` (`firtool` SV + Direct SV)**: **80/80 runs PASS** (20 kernels × `{1c, 50c DRAM}` × 2 SV flows), including **`flash_online_attn_4x8`** (`1,448 cyc` @ 1c / `1,640 cyc` @ 50c DRAM, `256` mixed-precision MACs, **`max|O_hw - O_f64| = 0.0066` (`0.86%` rel)** vs. IEEE-754 `float64`!).
- **Single-Core AXI4 (`LambdaGPUCoreAXI4_firtool.sv`)**: **10/10 runs PASS** with 4-beat `ARLEN=3` bursts (`tileGemm_4x4_wmma` `AR=2`, `bf16_gemm_4x4_wmma` `AR=2`, `fused_flash_attn_4x4` `AR=4`) + live backpressure + 0 `HAssert` violations.
- **Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`)**:
  - **1c DRAM**: **`573` wall cyc** (down from `628`, **-55 cyc**) | CSR(`cyc=76, ret=110, mma=320`) | **`AXI4 AR=8`** (**4.0× fewer ARs!**), `AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM spill!)** | **0/72 live `HAssert` violations** | **PASS**
  - **50c DRAM**: **`672` wall cyc** (down from `727`, **-55 cyc**) | CSR(`cyc=124, ret=110, mma=320`) | **`AXI4 AR=8`** (**4.0× fewer ARs!**), `AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM spill!)** | **0/72 live `HAssert` violations** | **PASS**
- **Complete Formal Verification & PPA Stack**:
  - **55 zero-`sorry` Lean 4 theorems** (`Audit.lean`, including `compileGemm4x4_end_to_end_spec`) + **5/5 bug-injection rejections**
  - **10/10 Z3 proofs `unsat`** (8 CEC + 16-cyc RTL BMC + Unbounded $k$-Induction) + **2/2 mutants `sat`**
  - **4/4 Yosys pure-I/O miter Backend LEC PASS** + **1/1 LEC mutant rejected**
  - **CIRCT `arcilator` LLVM IR**: `PipedTileCore` (`8,682` lines) + `LambdaMesh2x2SoC` (`26,869` lines)
  - **Yosys Xilinx 7-Series PPA (`PipedTileCore` + `u_sb`)**: **11,570 LCs**, **48 `DSP48E1`** (0 extra DSPs!), **15 BRAMs**, **128 `RAM64X1S`**, **5,479 FFs / 0 latches**, `ABC9` AIG depth **`44` (avg `2.62`)**, mapped LUT depth **`lev = 17` (avg `1.47`), `levB = 24`**.

---

## [2.5.0] — 2026-11-27 (GPU End-to-End Backend LEC, RTL-Level Z3 BMC + Unbounded $k$-Induction, Multi-Head FlashAttention-2 4-Core SoC & GitHub Actions CI)

### Added
- **Real RTL-Level Z3 BMC (16 Cycles) + Unbounded $k$-Induction (`make bmc`)** ([ScoreboardBMC.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ScoreboardBMC.lean), [Makefile](file:///home/unbalancedparen/projects/lambda-gpu/Makefile)):
  - Extracted `TileScoreboardCtrl` matching `PipedTileCore`'s exact `TQUEUE` (`Q0/Q1`, depth 2, `alloc`/`ready`/`head`/`tail` + DMA inflight counters) and `W_MMA` occupancy controller with **7 formal 1-inductive `HAssert` invariants** (`q0_ready_le_alloc`, `q1_ready_le_alloc`, `q0_alloc_le_2`, `q1_alloc_le_2`, `q0_inflight_exact`, `q1_inflight_exact`, `mma_busy_has_tiles`).
  - Proved **UNSAT** by BOTH **16-cycle Z3 BMC** (`TileScoreboardCtrl_bmc.smt2`) AND **Unbounded $k$-Induction ($t \in [0, \infty)$)** (`TileScoreboardCtrl_kind.smt2`), PLUS non-vacuity overflow mutant (`Mutant_TileScoreboardCtrl_bug_bmc.smt2`) caught as **`sat`**!
- **GPU End-to-End Backend LEC (`make lec`)** ([Makefile](file:///home/unbalancedparen/projects/lambda-gpu/Makefile), [GenMain.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/GenMain.lean)):
  - Enabled `--lowering-options=disallowLocalVariables,disallowPackedArrays` in CIRCT `firtool` so Yosys cleanly parses all generated CIRCT SystemVerilog (including `PipedTileCore_firtool.sv`!).
  - Proved **`Direct SV ≡ CIRCT firtool SV`** via Yosys 8-cycle pure-I/O miter SAT across **4/4 GPU controller & SoC interconnect modules** (`TileScoreboardCtrl`, `SplitToAXI4Bridge`, `AXI4Mux4`, `AXI4LiteCSR`) + **1/1 non-vacuity mutant (`TileScoreboardCtrl_mutant.sv`) REJECTED**!
- **Upgraded 4-Core `LambdaMesh2x2` & `LambdaMesh2x2SoC` Heterogeneous Multi-Head Workload** ([V2Kernels.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Kernels/V2Kernels.lean), [tb_mesh_soc.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_mesh_soc.cpp), [tb_mesh_noc.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_mesh_noc.cpp)):
  - Upgraded Core 3 to execute **live Mixed-Precision Online-Softmax FlashAttention-2 (`meshNoCCore3FlashAttn`: `W_MMA_BF16_F32` + warp-parallel Softmax `EXP2`/`RCP`/`MUL` → FP32)** concurrently alongside Cores 0–2's zero-DRAM-spill 3-stage Tile-NoC Attention pipeline (`Y = ((Q×Kᵀ)×V)×W_O`) over the single shared 128-bit ARM AXI4 DRAM bus!
- **GitHub Actions CI Workflow** ([ci.yml](file:///home/unbalancedparen/projects/lambda-gpu/.github/workflows/ci.yml)):
  - Automated Nix CI running `make all verilator-direct yosys` (all Lean proofs, 8 Z3 CEC + 2 Z3 RTL BMC/k-Ind + 2 mutants, 4 Yosys LEC + mutant, CIRCT `firtool` + `arcilator`, 76/76 Verilator core + Mesh + AXI4 + 4-core SoC, axiom audit, bug-injection, and Yosys PPA) on every push/PR to `main`.

### Verified (100% Bit-for-Bit Pass)
- **Full 4-Core GPU SoC (`LambdaMesh2x2SoC_firtool.sv`)**:
  - **1c DRAM**: `628` wall cyc | CSR(`cyc=120, ret=110, mma=320`) | `AXI4 AR=32, AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM spill for `S` & `O`!)** | **0/55 `HAssert` violations** | **PASS**
  - **50c DRAM**: `727` wall cyc | CSR(`cyc=170, ret=110, mma=320`) | `AXI4 AR=32, AW=12, W=12, B=12` | **`CoreWr=[0,0,4,8]` (0 DRAM spill!)** | **0/55 `HAssert` violations** | **PASS**
- **Hierarchical 2×2 Mesh (`LambdaMesh2x2_firtool.sv`)**: PASS at 1c (`535` wall cyc) & 50c (`631` wall cyc), **`320` aggregate MMA MACs**, `2` direct Tile NoC hops, `0` DRAM spill bytes!
- **Single-Core `PipedTileCore` (`firtool` SV + Direct SV)**: **76/76 PASS**, **10/10 AXI4 Core PASS**.
- **Complete Formal Verification Stack**:
  - **52 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 bug-injection rejections**
  - **10/10 positive Z3 proofs `unsat`** (8 CEC + 16-cyc RTL BMC + Unbounded $k$-Induction) + **2/2 mutants `sat`**
  - **4/4 Yosys pure-I/O miter Backend LEC PASS** + **1/1 LEC mutant rejected**
  - **CIRCT `arcilator` LLVM IR**: `PipedTileCore` (`8,612` lines) + `LambdaMesh2x2SoC` (`26,123` lines)
  - **Real Post-Route Lattice ECP5-85F-8 Timing (`nextpnr-ecp5`)**: **`54.15 MHz`** (`6.78 ns` logic + `11.69 ns` routing, `48/156 MULT18X18D`, `20/208 DP16KD`).

---

## [2.4.0] — 2026-11-27 (True Mixed-Precision Online-Softmax FlashAttention-2, Zero-DSP `EXP2`/`RCP`, Shared-DSP `V_BF16_MUL`, 54.15 MHz Post-Route ECP5 & 52 Zero-`sorry` Proofs)

### Added
- **Native Mixed-Precision Softmax & ML Vector ISA Extensions (8 New Opcodes at ZERO Extra DSPs!)** ([ISA.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/ISA.lean), [Asm.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/Asm.lean), [BF16.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/BF16.lean), [ALU.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ALU.lean), [PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean)):
  - Added `V_FP32_TO_BF16` (`0x37`), `V_BF16_TO_FP32` (`0x38`), `V_FP32_MAX` (`0x39`), **`V_BF16_EXP2` (`0x3A`)**, **`V_BF16_RCP` (`0x3B`)**, **`V_BF16_ADD` (`0x3C`)**, **`V_BF16_SUB` (`0x3D`)**, and **`V_BF16_MUL` (`0x3E`)**.
  - **Zero-DSP Hardware `V_BF16_EXP2`** (`bf16Exp2Spec/Expr/Wire`): Q6.7 fixed-point shift + 16-entry concave correction LUT (`<0.4%` fractional error, **0.00% bit-exact** on every integer $k \in [-63, 63]$, proved strictly non-negative across all 65,536 BF16 inputs via `bf16Exp2Spec_nonneg`!).
  - **Zero-DSP Hardware `V_BF16_RCP`** (`bf16RcpSpec/Expr/Wire`): exact power-of-2 fast path + 32-entry mantissa LUT (`<1.5%` error, **0.00% exact** on all powers of 2!).
  - **Shared-DSP `V_BF16_MUL` (`bf16MulFromProdSpec/Expr/Wire`)**: Muxes Stage EX0's existing 32×32 lane multipliers (`ex0_vmul0..3`) for `V_BF16_MUL` mantissa multiply and completes sign/exponent/normalize in Stage EX1 with **ZERO extra DSPs** (proved bit-identical to `bf16MulSpec` across all $2^{32}$ inputs in `bf16MulFromProd_eq_bf16Mul`!), while `V_BF16_ADD` and `V_BF16_SUB` share a single wire-factored `bf16AddWire` per lane!
- **End-to-End Mixed-Precision Online-Softmax FlashAttention-2 Kernel (`flash_softmax_attn_4x4`)** ([V2Kernels.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Kernels/V2Kernels.lean), [tb_piped_core.cpp](file:///home/unbalancedparen/projects/lambda-gpu/sim/tb_piped_core.cpp)):
  - Computes $S_{\text{fp32}} = Q_{\text{bf16}} \times K^\top_{\text{bf16}}$ via `W_MMA_BF16_F32` → casts FP32→BF16 → warp-parallel `V_SHFL XOR` row-max reduction (`m_r`) → stable shift $S - m_r$ → hardware `V_BF16_EXP2` → warp-parallel `V_SHFL XOR` row-sum reduction (`l_r`) → hardware `V_BF16_RCP` + `V_BF16_MUL` ($P = e / l_r$) → $O_{\text{fp32}} = P_{\text{bf16}} \times V_{\text{bf16}}$ via `W_MMA_BF16_F32`!
  - Cross-checked against BOTH Lean's bit-exact `Golden` oracle AND an independent IEEE-754 `float64` mathematical `exp2`-softmax reference in Verilator!
- **7 New Lean 4 Proofs + 3 New Live Z3 CEC Proofs** ([BF16Proofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/BF16Proofs.lean), [ALUProofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/ALUProofs.lean), [Audit.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/Audit.lean)):
  - Proved `bf16MulFromProd_eq_bf16Mul` (`bv_decide`, $2^{32}$), `bf16Exp2Spec_nonneg` (`bv_decide`, $2^{16}$), `bf16Exp2Expr_eval_eq_spec`, `bf16RcpExpr_eval_eq_spec`, `bf16Exp2_exact_vectors`, `bf16Rcp_exact_vectors`, plus extended `valuExpr_eval_eq_spec` & `valuFromMulExpr_eval_eq_spec` to all 25 VALU opcodes (**52 zero-`sorry` Lean 4 theorems**!).
  - Added Z3 CEC proofs `CEC_BF16Exp2_wire_vs_spec.smt2`, `CEC_BF16Rcp_wire_vs_spec.smt2`, and `CEC_BF16MulFromProd_wire_vs_spec.smt2` (**8/8 positive CEC `unsat` + 1/1 mutant `sat`**!).

### Verified (100% Bit-for-Bit Pass)
- **Single-Core `PipedTileCore` (`firtool` SV + Direct SV)**: **76/76 runs PASS** (19 kernels × `{1c, 50c DRAM}` × 2 SV flows), including **`flash_softmax_attn_4x4`** (`536 cyc` @ 1c / `632 cyc` @ 50c DRAM, `128` mixed-precision MACs, **`max|rowSum(P) - 1| = 0.0159`**, **`max|O_hw - O_f64| = 0.0290` (`1.65%` rel)** vs. IEEE-754 `float64`!).
- **Hierarchical 2×2 Mesh, 10/10 AXI4 Core & Full 4-Core GPU SoC (`LambdaMesh2x2SoC`)**: ALL PASS (`254`/`309` SoC wall cyc, 0 DRAM spill, 0/55 `HAssert` violations).
- **Live Z3 CEC (`make cec`)**: **8/8 `unsat` + 1/1 mutant `sat`**; **CIRCT `arcilator`**: `PipedTileCore` (`8,612` LLVM IR lines) + `LambdaMesh2x2SoC` (`26,123` lines); **52 zero-`sorry` Lean 4 theorems** + **5/5 bug-injection rejections**.
- **Real Post-Route FPGA Timing (`nextpnr-ecp5` on Lattice ECP5-85F-8, 40nm)**:
  - **`Fmax = 54.15 MHz`** (**`6.78 ns` logic** + `11.69 ns` routing = `18.47 ns`, beating v2.3's `53.67 MHz` even with full Softmax ML hardware!), **`48/156` `MULT18X18D` (`30%`, ZERO extra DSPs!)**, **`20/208` `DP16KD` (`9%`)**, **`22,197/83,640` LUT4s (`26%`)**, **`6,355/83,640` FFs (`7%`)**.
- **Yosys Xilinx 7-Series PPA & `ABC9` Timing (`PipedTileCore`)**:
  - **11,501 LCs**, **48 `DSP48E1`** (**0 extra DSPs!**), **15 BRAMs**, **128 `RAM64X1S`**, **5,474 FFs / 0 latches**, `ABC9` mapped LUT depth **`lev = 17` (avg `1.48`)**, `levB = 24` (unchanged from v2.3!), AIG depth **`45` (avg `2.64`)**.

---

## [2.3.0] — 2026-11-27 (6-Stage `PipedTileCore`, 3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core, 53.67 MHz Post-Route ECP5, CIRCT `arcilator` & 45 Zero-`sorry` Proofs)

### Added
- **6-Stage Pipelined `PipedTileCore` (`IF → ID/RF → OP [Resolve] → EX0 [Mul] → EX1 [Zero-Mul ALU+SMEM+Engines] → WB`)** ([PipedTileCore.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/PipedTileCore.lean), [ALU.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/ALU.lean), [ALUProofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/ALUProofs.lean)):
  - Guided directly by `nextpnr-ecp5`'s v2.2 post-route critical path (`DP16KD BRAM + resolveOpnd → MULT18X18D → VALU`), split Execute into three dedicated stages: `OP` (operand resolve only), `EX0` (`s2r_* → MULT18X18D → s25_*`, pure FF-to-FF multipliers + `dp4aDotExpr`), and `EX1` (zero-multiplier `saluFromMulExpr` / `valuFromMulExpr`, proved bit-exact against `saluSpec`/`valuSpec` in `ALUProofs.lean`!).
  - Cut real post-route ECP5-85F logic delay by **1.53× (`10.36 ns` → `6.76 ns`)**, boosting real post-route `Fmax` from **`44.96 MHz` → `53.67 MHz` (+19.4%)** even while adding a full 23-bit mantissa IEEE-754 FP32 Tensor Core!
- **3-Stage Mixed-Precision `BF16 × BF16 → FP32` Tensor Core (`W_MMA_BF16_F32`, `0x67`) at ZERO Extra DSPs** ([ISA.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Spec/ISA.lean), [BF16.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/HDL/BF16.lean), [BF16Proofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/BF16Proofs.lean), [V2Kernels.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Kernels/V2Kernels.lean)):
  - Proved **`bf16MulToFp32_hi16_eq_bf16Mul`** (`bv_decide` across all $2^{32}$ inputs): the top 16 bits `[31:16]` of lossless widening `bf16MulToFp32Spec` are **bit-for-bit identical** to `bf16MulSpec`, letting ONE shared 4-wide multiplier array power BOTH `W_MMA_BF16` and `W_MMA_BF16_F32` at **0 extra DSPs** (still **48 `DSP48E1`** / **48 `MULT18X18D`**)!
  - Exploited the 4-cycle row distance (`K`-outer / `Row`-inner) to pipeline the Matrix Engine into **3 stages with ZERO RAW hazards**: `M0` (`bf16MulToFp32Wire`) → `M1` (`fp32AddStage1Wire`: magnitude compare + alignment shift + 25b add/sub) → `M2` (`fp32AddStage2Wire`: balanced log-depth 24-bit `clz24Expr` + normalize shift + pack → `tmem0`).
  - Added native **`bf16_f32_gemm_4x4`** mixed-precision GEMM kernel + live Z3 CEC proofs **`CEC_BF16MulToFp32_wire_vs_spec.smt2`** (all $2^{32}$ inputs → **`unsat`**) and **`CEC_FP32Add_wire_vs_spec.smt2`** (proving the 2-stage `fp32AddStage1Wire → fp32AddStage2Wire` split ≡ `fp32AddSpec` across all $2^{64}$ inputs → **`unsat`**!).
- **Small-Step Operational Semantics Hoare Lemmas (`CompilerProofs.lean`)** ([CompilerProofs.lean](file:///home/unbalancedparen/projects/lambda-gpu/LambdaGPU/Proofs/CompilerProofs.lean)):
  - Added 7 zero-`sorry` operational semantics lemmas on `Golden.stepWarp` (`stepWarp_s_movi`, `stepWarp_t_clear`, `stepWarp_dma_push`, `stepWarp_w_mma_i8`, `stepWarp_w_mma_bf16`, `stepWarp_w_mma_bf16_f32`, `stepWarp_s_end`) built on `decodeRaw_encodeRaw` and `mkMovi_imm32` — bringing total audited GPU theorems from **33 → 45**!
- **CIRCT `arcilator` LLVM IR Compilation (`make arcilator`)** ([Makefile](file:///home/unbalancedparen/projects/lambda-gpu/Makefile)):
  - Compiles both `PipedTileCore` (`7,935` lines LLVM IR) and the full 4-core `LambdaMesh2x2SoC` (`25,362` lines LLVM IR) cleanly through `firtool --ir-hw → arcilator --emit-llvm`.

### Verified (100% Bit-for-Bit Pass)
- **Single-Core `PipedTileCore` (`firtool` SV + Direct SV)**: **72/72 runs PASS** (18 kernels × `{1c, 50c DRAM}` × 2 SV flows), including **`bf16_f32_gemm_4x4`** (`118 cyc` @ 1c / `166 cyc` @ 50c DRAM, `64` mixed-precision MACs), **16.22× GEMM ablation**, **3.09× SIMT latency hiding**, **1.57× warp-specialized overlap**.
- **Hierarchical 2×2 Mesh (`LambdaMesh2x2`) & Full 4-Core GPU SoC (`LambdaMesh2x2SoC`)**: PASS at BOTH 1c (`254` SoC wall cyc) AND 50c DRAM (`309` SoC wall cyc) under live AXI4/AXI4-Lite backpressure, `256` MMA MACs, **0 DRAM bytes spilled (`CoreWr=[0,0,4,4]`)**, **0/55 live `HAssert` violations**; **10/10 AXI4 core runs PASS**.
- **Live Z3 CEC Soundness Suite (`make cec`)**: **5/5 positive CEC proofs `unsat`** + **1/1 non-vacuity mutant `sat`**.
- **Formal Audits**: **45 zero-`sorry` Lean 4 theorems** (`Audit.lean`) + **5/5 injected GPU bugs rejected** (`bug_injection_test.sh`).
- **Real Post-Route FPGA Timing (`nextpnr-ecp5` on Lattice ECP5-85F-8, 40nm)**:
  - **`Fmax = 53.67 MHz`** (**`6.76 ns` logic** + `11.87 ns` routing = `18.63 ns`, **+19.4% faster** than v2.2's `44.96 MHz` with **35% less logic delay**!), **`48/156` `MULT18X18D` (`30%`, ZERO extra DSPs!)**, **`20/208` `DP16KD` (`9%`)**, **`18,979/83,640` LUT4s (`22%`)**, **`6,355/83,640` FFs (`7%`)**.
- **Yosys Xilinx 7-Series PPA & `ABC9` Timing (`PipedTileCore`)**:
  - **10,346 LCs**, **48 `DSP48E1`** (`2.33×` fewer than Sparkle v1, **0 extra DSPs** for FP32 Tensor Core!), **15 BRAMs**, **128 `RAM64X1S`**, **5,474 FFs / 0 latches**.
  - `ABC9` mapped LUT depth **`lev = 16` (avg `1.65`)** (down from `27` / avg `3.33` in Sparkle v1 — **`1.69×` peak / `2.02×` avg shallower!**), AIG depth **`44` (avg `2.81`)** vs. **`107` (avg `11.15`)** (**`3.97×` shallower avg!**), `levB = 24` (vs. `35` in Sparkle v1).

---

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
