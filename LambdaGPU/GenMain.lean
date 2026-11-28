import LambdaHDL
import LambdaGPU.Config
import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm
import LambdaGPU.Spec.Golden
import LambdaGPU.HDL.PipedTileCore
import LambdaGPU.HDL.Mesh2x2
import LambdaGPU.HDL.CoreAXI4
import LambdaGPU.HDL.Mesh2x2SoC
import LambdaGPU.HDL.ScoreboardBMC
import LambdaGPU.Kernels.Basic
import LambdaGPU.Kernels.Phase2
import LambdaGPU.Kernels.V2Kernels
import LambdaGPU.Compiler.TileDSL

/-!
# λ-GPU v2 Hardware Generator & Golden Test Oracle (`LambdaGPU.GenMain`)

1. Statically checks BOTH `PipedTileCore` and hierarchical `LambdaMesh2x2` via `LambdaHDL.Check.checkDesign`!
2. Emits FIRRTL 4.0 (for CIRCT `firtool`) + Direct SystemVerilog for BOTH designs!
3. Evaluates ALL 14 single-core kernels (Phase 1 + Phase 2 + Phase 3 + BF16 + Latency-Hiding +
   K-Tiled GEMM) AND the 2×2 Multi-Core Tile-NoC Fused Attention pipeline on Lean's exact
   `LambdaGPU.Golden` model, emitting bit-exact C++ test vectors (`gen/v2_golden_tests.h`)!
-/

open LambdaHDL LambdaGPU LambdaGPU.ISA LambdaGPU.Asm LambdaGPU.Golden LambdaGPU.Kernels LambdaGPU.Compiler LambdaGPU.HDL

private def fmtHex64 (v : BitVec 64) : String :=
  let s := String.ofList (Nat.toDigits 16 v.toNat)
  s!"0x{s}ULL"

private def fmtHex32 (v : BitVec 32) : String :=
  let s := String.ofList (Nat.toDigits 16 v.toNat)
  s!"0x{s}u"

private def emitKernelStruct (name : String) (warpMask : Nat) (prog : Array InstrWord)
    (initGmem : Array (BitVec 32)) (checkOff checkLen : Nat) : String :=
  let rawProg := assemble prog
  let activeWarps :=
    if warpMask == 0xF then 4
    else if warpMask == 0x3 then 2
    else 1
  let cfg : GPUConfig := { numWarps := activeWarps, numLanes := 4, gmemWords := 256, smemWords := 256 }
  let fin := runCore (initCore cfg rawProg initGmem) 50000
  let imemStr := String.intercalate ", " (rawProg.toList.map fmtHex64)
  let initStr := String.intercalate ", " (initGmem.toList.map fmtHex32)
  let expSlice := (List.range checkLen).map fun i => fin.gmem.getD (checkOff + i) 0#32
  let expStr := String.intercalate ", " (expSlice.map fmtHex32)
  String.intercalate "\n" [
    s!"static const uint64_t k_{name}_imem[] = \{{imemStr}};",
    s!"static const uint32_t k_{name}_init[] = \{{initStr}};",
    s!"static const uint32_t k_{name}_exp[]  = \{{expStr}};",
    s!"static const V2KernelTest kTest_{name} = \{",
    s!"  \"{name}\", {warpMask}u, {rawProg.size}, k_{name}_imem,",
    s!"  {initGmem.size}, k_{name}_init, {checkOff}, {checkLen}, k_{name}_exp",
    "};",
    ""
  ]

/-- Pure 4×4 matrix multiply helper for Mesh golden oracle (`C = A × B`). -/
private def matMul4x4Pure (a b : Array (BitVec 32)) : Array (BitVec 32) :=
  Array.ofFn (n := 16) fun ⟨idx, _⟩ =>
    let r := idx / 4
    let c := idx % 4
    (List.range 4).foldl (fun acc k => acc + a[r * 4 + k]! * b[k * 4 + c]!) 0#32

/-- Pure 4×4 BF16 matrix multiply helper (`C = A × B` in BF16). -/
private def matMul4x4BF16Pure (a b : Array (BitVec 32)) : Array (BitVec 32) :=
  Array.ofFn (n := 16) fun ⟨idx, _⟩ =>
    let r := idx / 4
    let c := idx % 4
    let res16 := (List.range 4).foldl (fun acc k =>
      LambdaGPU.HDL.BF16.bf16MacSpec
        (BitVec.extractLsb' 0 16 a[r * 4 + k]!)
        (BitVec.extractLsb' 0 16 b[k * 4 + c]!) acc
    ) 0#16
    BitVec.zeroExtend 32 res16

private def buildGoldenHeader : String :=
  -- Shared deterministic test matrices
  let matA : Array (BitVec 32) := (Array.range 16).map fun i => BitVec.ofNat 32 (i + 1)
  let matB : Array (BitVec 32) := #[
    1#32, 0#32, 2#32, 1#32,
    0#32, 1#32, 1#32, 2#32,
    1#32, 2#32, 0#32, 1#32,
    2#32, 1#32, 1#32, 0#32
  ]
  -- 4×8 A and 8×4 B for 2-tile warp-specialized GEMM
  let matA4x8 : Array (BitVec 32) := (Array.range 32).map fun i => BitVec.ofNat 32 ((i % 7) + 1)
  let matB8x4 : Array (BitVec 32) := (Array.range 32).map fun i => BitVec.ofNat 32 ((i % 5) + 1)

  -- 4×16 A and 16×4 B for 4-tile (K=16) 50-cycle DRAM overlap benchmark
  let matA4x16 : Array (BitVec 32) := (Array.range 64).map fun i => BitVec.ofNat 32 ((i % 5) + 1)
  let matB16x4 : Array (BitVec 32) := (Array.range 64).map fun i => BitVec.ofNat 32 ((i % 3) + 1)

  -- BFloat16 4×4 matrices (exact BF16 encodings: 1.0=0x3F80, 2.0=0x4000, 1.5=0x3FC0, 0.5=0x3F00, -1.0=0xBF80)
  let bf16A : Array (BitVec 32) := #[
    0x3F80#32, 0x4000#32, 0x3F00#32, 0x0000#32, -- [1.0, 2.0, 0.5, 0.0]
    0x3FC0#32, 0x3F80#32, 0x0000#32, 0x4000#32, -- [1.5, 1.0, 0.0, 2.0]
    0xBF80#32, 0x4000#32, 0x3F80#32, 0x3F00#32, -- [-1.0, 2.0, 1.0, 0.5]
    0x4000#32, 0x3F00#32, 0x3FC0#32, 0x3F80#32  -- [2.0, 0.5, 1.5, 1.0]
  ]
  let bf16B : Array (BitVec 32) := #[
    0x4000#32, 0x3F80#32, 0x0000#32, 0x3F00#32, -- [2.0, 1.0, 0.0, 0.5]
    0x3F80#32, 0x4000#32, 0x3FC0#32, 0x0000#32, -- [1.0, 2.0, 1.5, 0.0]
    0x4000#32, 0xBF80#32, 0x3F80#32, 0x4000#32, -- [2.0, -1.0, 1.0, 2.0]
    0x3F00#32, 0x3F80#32, 0x4000#32, 0x3F80#32  -- [0.5, 1.0, 2.0, 1.0]
  ]

  -- Latency-hiding 16-word vectors A[0..15], B[16..31], C[32..47]
  let latInit : Array (BitVec 32) :=
    ((Array.range 16).map fun i => BitVec.ofNat 32 (i * 3 + 1)) ++
    ((Array.range 16).map fun i => BitVec.ofNat 32 (100 + i * 2))

  -- Test definitions
  let t1 := emitKernelStruct "vecAdd" 0x1 (vecAddKernel 0 16 32 16)
    (((Array.range 16).map fun i => BitVec.ofNat 32 (i + 1)) ++
     ((Array.range 16).map fun i => BitVec.ofNat 32 (10 * (i + 1)))) 32 16

  let t2 := emitKernelStruct "matMul_4x4_simt" 0x1 (matMul4x4Kernel 0 16 32)
    (matA ++ matB) 32 16

  let t3 := emitKernelStruct "reduceSum_shfl" 0x1 (reduceSum4Kernel 0 16)
    #[10#32, 20#32, 30#32, 40#32] 16 4

  let t4 := emitKernelStruct "divergent_pred" 0x1 (divergentPredKernel 0 16)
    #[5#32, 12#32, 8#32, 15#32] 16 4

  let t5 := emitKernelStruct "exec_divergence" 0x1 (execDivergenceKernel 0 16)
    #[3#32, 7#32, 11#32, 20#32] 16 4

  let t6 := emitKernelStruct "dp4a_int8x4" 0x1 (dp4aKernel 0 16 32)
    (#[0x01020304#32, 0xFF01FE02#32, 0x05050505#32, 0xF010F010#32] ++
     Array.replicate 12 0#32 ++
     #[0x01010101#32, 0x02020202#32, 0x01FF01FF#32, 0x01010101#32]) 32 4

  let t7 := emitKernelStruct "multiWarp_shared_bar" 0xF (multiWarpSharedBarKernel 0 32)
    ((Array.range 16).map fun i => BitVec.ofNat 32 (100 + i)) 32 16

  let t8 := emitKernelStruct "bankConflict_4way" 0x1 (bankConflictKernel 0 32)
    ((Array.range 16).map fun i => BitVec.ofNat 32 (i * 10 + 1)) 32 16

  let t9 := emitKernelStruct "tileGemm_4x4_wmma" 0x1 (compileGemm4x4 0 16 32)
    (matA ++ matB) 32 16

  let t10 := emitKernelStruct "warpSpec_gemm_4x8x4" 0x3 (compileWarpSpecGemmFixed 0 32 64 2 8 4)
    (matA4x8 ++ matB8x4) 64 16

  let t11 := emitKernelStruct "fused_flash_attn_4x4" 0x1 (compileFusedAttention4x4 0 16 32 48 64)
    (matA ++ matB ++ matA) 64 16

  let t12 := emitKernelStruct "bf16_gemm_4x4_wmma" 0x1 (bf16Gemm4x4Kernel 0 16 32)
    (bf16A ++ bf16B) 32 16

  let t13 := emitKernelStruct "latHide_1warp_16w" 0x1 (latencyHidingKernel 0 16 32 4)
    latInit 32 16

  let t14 := emitKernelStruct "latHide_4warp_16w" 0xF (latencyHidingKernel 0 16 32 1)
    latInit 32 16

  let t15 := emitKernelStruct "tiledGemm_4x16x4_1warp" 0x1 (singleWarpTiledGemmKernel 0 64 128 4 16 4)
    (matA4x16 ++ matB16x4) 128 16

  let t16 := emitKernelStruct "tiledGemm_4x16x4_2warp_spec" 0x3 (compileWarpSpecGemmFixed 0 64 128 4 16 4)
    (matA4x16 ++ matB16x4) 128 16

  let t17 := emitKernelStruct "bf16_fused_attn_4x4" 0x1 (bf16FusedAttn4x4Kernel 0 16 32 48 64)
    (bf16A ++ bf16B ++ bf16A) 64 16

  let t18 := emitKernelStruct "bf16_f32_gemm_4x4" 0x1 (bf16F32Gemm4x4Kernel 0 16 32)
    (bf16A ++ bf16B) 32 16

  let t19 := emitKernelStruct "flash_softmax_attn_4x4" 0x1 (flashSoftmaxAttn4x4Kernel 0 16 32 48 64)
    (bf16A ++ bf16B ++ bf16A) 64 16

  -- Second distinct K/V block for true Multi-Block Online-Rescaling FlashAttention-2 (N=8: 2 × 4×4 blocks!)
  let bf16K1T : Array (BitVec 32) := #[
    0x3F00#32, 0x3F80#32, 0x4000#32, 0xBF80#32, -- [0.5, 1.0, 2.0, -1.0]
    0x3FC0#32, 0x0000#32, 0x3F80#32, 0x4000#32, -- [1.5, 0.0, 1.0, 2.0]
    0x3F80#32, 0x4000#32, 0x3F00#32, 0x0000#32, -- [1.0, 2.0, 0.5, 0.0]
    0x0000#32, 0x3FC0#32, 0xBF80#32, 0x3F80#32  -- [0.0, 1.5, -1.0, 1.0]
  ]
  let bf16V1 : Array (BitVec 32) := #[
    0x3F80#32, 0x3F00#32, 0x4000#32, 0x3FC0#32, -- [1.0, 0.5, 2.0, 1.5]
    0x4000#32, 0x3FC0#32, 0x3F80#32, 0x3F00#32, -- [2.0, 1.5, 1.0, 0.5]
    0x3F00#32, 0x4000#32, 0x3FC0#32, 0x3F80#32, -- [0.5, 2.0, 1.5, 1.0]
    0x3FC0#32, 0x3F80#32, 0x3F00#32, 0x4000#32  -- [1.5, 1.0, 0.5, 2.0]
  ]
  -- Memory map: Q@0, K0T@16, K1T@32, V0@48, V1@64, tmpP@80, Out@96
  let t20 := emitKernelStruct "flash_online_attn_4x8" 0x1 (flashOnlineAttn4x8Kernel 0 16 32 48 64 80 96)
    (bf16A ++ bf16B ++ bf16K1T ++ bf16A ++ bf16V1) 96 16

  -- 2×2 Mesh Direct Hardware Tile-NoC Fused Attention + Concurrent Core 3 FlashAttention-2 Head!
  let meshQ  := matA
  let meshKT := matB
  let meshV  := matB
  let meshWO : Array (BitVec 32) := #[
    2#32, 0#32, 0#32, 1#32,
    0#32, 2#32, 1#32, 0#32,
    1#32, 0#32, 2#32, 0#32,
    0#32, 1#32, 0#32, 2#32
  ]
  let meshS  := matMul4x4Pure meshQ meshKT
  let meshO  := matMul4x4Pure meshS meshV
  let meshY  := matMul4x4Pure meshO meshWO

  let mc0 := assemble (meshNoCAttnCore0 0 16)
  let mc1 := assemble (meshNoCAttnCore1 32)
  let mc2 := assemble (meshNoCAttnCore2 48 64)
  -- Core 3 runs full mixed-precision Online-Softmax FlashAttention-2 (Q=bf16A@80, KT=bf16B@96, V=bf16A@80, tmpP@112, O_fp32@128)!
  let mc3 := assemble (meshNoCCore3FlashAttn 80 96 80 112 128)
  let meshInitMem := meshQ ++ meshKT ++ meshV ++ meshWO ++ Array.replicate 16 0#32 ++ bf16A ++ bf16B
  let cfg1 : GPUConfig := { numWarps := 1, numLanes := 4, gmemWords := 256, smemWords := 256 }
  let c3Fin := runCore (initCore cfg1 mc3 meshInitMem) 50000
  let meshFlashOut : List (BitVec 32) := (List.range 16).map fun i => c3Fin.gmem.getD (128 + i) 0#32

  let meshBlock := String.intercalate "\n" [
    s!"static const uint64_t kMesh_c0_imem[] = \{{String.intercalate ", " (mc0.toList.map fmtHex64)}};",
    s!"static const uint64_t kMesh_c1_imem[] = \{{String.intercalate ", " (mc1.toList.map fmtHex64)}};",
    s!"static const uint64_t kMesh_c2_imem[] = \{{String.intercalate ", " (mc2.toList.map fmtHex64)}};",
    s!"static const uint64_t kMesh_c3_imem[] = \{{String.intercalate ", " (mc3.toList.map fmtHex64)}};",
    s!"static const uint32_t kMesh_init_gmem[] = \{{String.intercalate ", " (meshInitMem.toList.map fmtHex32)}};",
    s!"static const uint32_t kMesh_exp_Y[]     = \{{String.intercalate ", " (meshY.toList.map fmtHex32)}};",
    s!"static const uint32_t kMesh_exp_FlashAttn[] = \{{String.intercalate ", " (meshFlashOut.map fmtHex32)}};",
    ""
  ]

  let testNames := #[
    "vecAdd", "matMul_4x4_simt", "reduceSum_shfl", "divergent_pred",
    "exec_divergence", "dp4a_int8x4", "multiWarp_shared_bar", "bankConflict_4way",
    "tileGemm_4x4_wmma", "warpSpec_gemm_4x8x4", "fused_flash_attn_4x4", "bf16_gemm_4x4_wmma",
    "latHide_1warp_16w", "latHide_4warp_16w",
    "tiledGemm_4x16x4_1warp", "tiledGemm_4x16x4_2warp_spec", "bf16_fused_attn_4x4",
    "bf16_f32_gemm_4x4", "flash_softmax_attn_4x4", "flash_online_attn_4x8"
  ]
  let tableEntries := String.intercalate ",\n" (testNames.toList.map fun n => s!"  &kTest_{n}")

  String.intercalate "\n" [
    "// Auto-generated by `lambda-gpu-gen` (v2.6 on `lambda-hdl` v0.11 — ZERO Sparkle!)",
    "#pragma once",
    "#include <cstdint>",
    "",
    "struct V2KernelTest {",
    "  const char* name;",
    "  uint8_t warp_mask;",
    "  int imem_len;",
    "  const uint64_t* imem;",
    "  int init_len;",
    "  const uint32_t* init_gmem;",
    "  int check_off;",
    "  int check_len;",
    "  const uint32_t* exp_gmem;",
    "};",
    "",
    t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20,
    "static const V2KernelTest* kAllV2Tests[] = {",
    tableEntries,
    "};",
    s!"static const int kNumV2Tests = {testNames.size};",
    "",
    meshBlock
  ]

private def mkBF16MulWireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulWireMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    let r ← LambdaGPU.HDL.BF16.bf16MulWire "m" a b
    LambdaHDL.Builder.output "out" r

private def mkBF16MulExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulExprMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16MulExpr a b)

private def mkBF16AddWireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16AddWireMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    let r ← LambdaGPU.HDL.BF16.bf16AddWire "a" a b
    LambdaHDL.Builder.output "out" r

private def mkBF16AddExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16AddExprMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16AddExpr a b)

private def mkBF16MulToFp32WireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulToFp32WireMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    let r ← LambdaGPU.HDL.BF16.bf16MulToFp32Wire "mf" a b
    LambdaHDL.Builder.output "out" r

private def mkBF16MulToFp32ExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulToFp32ExprMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16MulToFp32Expr a b)

private def mkFP32AddWireMod : HModule :=
  LambdaHDL.Builder.buildModule "FP32AddWireMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 32
    let b ← LambdaHDL.Builder.inputBV "b" 32
    let r ← LambdaGPU.HDL.BF16.fp32AddWire "fa" a b
    LambdaHDL.Builder.output "out" r

private def mkFP32AddExprMod : HModule :=
  LambdaHDL.Builder.buildModule "FP32AddExprMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 32
    let b ← LambdaHDL.Builder.inputBV "b" 32
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.fp32AddExpr a b)

private def mkBF16Exp2WireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16Exp2WireMod" do
    let x ← LambdaHDL.Builder.inputBV "x" 16
    let r ← LambdaGPU.HDL.BF16.bf16Exp2Wire "e2" x
    LambdaHDL.Builder.output "out" r

private def mkBF16Exp2ExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16Exp2ExprMod" do
    let x ← LambdaHDL.Builder.inputBV "x" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16Exp2Expr x)

private def mkBF16RcpWireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16RcpWireMod" do
    let x ← LambdaHDL.Builder.inputBV "x" 16
    let r ← LambdaGPU.HDL.BF16.bf16RcpWire "rc" x
    LambdaHDL.Builder.output "out" r

private def mkBF16RcpExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16RcpExprMod" do
    let x ← LambdaHDL.Builder.inputBV "x" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16RcpExpr x)

private def mkBF16MulFromProdWireMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulFromProdWireMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    let p ← LambdaHDL.Builder.inputBV "p" 16
    let r ← LambdaGPU.HDL.BF16.bf16MulFromProdWire "mp" a b p
    LambdaHDL.Builder.output "out" r

private def mkBF16MulFromProdExprMod : HModule :=
  LambdaHDL.Builder.buildModule "BF16MulFromProdExprMod" do
    let a ← LambdaHDL.Builder.inputBV "a" 16
    let b ← LambdaHDL.Builder.inputBV "b" 16
    let p ← LambdaHDL.Builder.inputBV "p" 16
    LambdaHDL.Builder.output "out" (LambdaGPU.HDL.BF16.bf16MulFromProdExpr a b p)

def main : IO Unit := do
  let outDir : System.FilePath := "gen"
  IO.FS.createDirAll outDir

  let designs : List HDesign := [
    pipedTileCoreDesign, lambdaMesh2x2Design, lambdaGPUCoreAXI4Design, lambdaMesh2x2SoCDesign,
    tileScoreboardCtrlDesign,
    { top := "SplitToAXI4Bridge", modules := [LambdaHDL.Protocols.AXI4.splitToAXI4Bridge "SplitToAXI4Bridge"] },
    { top := "AXI4Mux4", modules := [LambdaHDL.Protocols.AXI4Mux4.axi4Mux4 "AXI4Mux4"] },
    { top := "AXI4LiteCSR", modules := [LambdaHDL.Protocols.AXI4Lite.gpuAXI4LiteCSR "AXI4LiteCSR"] }
  ]
  for d in designs do
    -- Static well-formedness, type safety, port ABI & combinational acyclicity check!
    match LambdaHDL.Check.checkDesign d with
    | .error err =>
      throw <| IO.userError s!"[lambda-gpu-gen] Static check FAILED for {d.top}: {err}"
    | .ok () =>
      IO.println s!"[lambda-gpu-gen] Static well-formedness & acyclicity check PASSED for {d.top}"

    let firPath := outDir / s!"{d.top}.fir"
    let svPath  := outDir / s!"{d.top}.sv"
    IO.FS.writeFile firPath (LambdaHDL.Backend.FIRRTL.emitDesign d)
    IO.FS.writeFile svPath  (LambdaHDL.Backend.Verilog.emitDesign d)
    IO.println s!"[lambda-gpu-gen] Emitted {firPath} and {svPath} ({d.modules.length} module(s))"

  -- Auto-generate C header for AXI4-Lite GPU SoC CSRs (zero RTL/SW address drift!)
  IO.FS.writeFile (outDir / "gpu_soc_csr.h")
    (LambdaHDL.Protocols.AXI4Lite.emitCSRHeader "GPU_SOC_CSR_H" "GPU_CSR" LambdaHDL.Protocols.AXI4Lite.gpuSoCCSRs)

  -- Emit live Z3 Combinational Equivalence Checks (closing BF16 & BF16->FP32 wire-DAG <-> Spec gap!)
  IO.FS.writeFile (outDir / "CEC_BF16Mul_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16Mul_wire_vs_expr" mkBF16MulWireMod mkBF16MulExprMod "out")
  IO.FS.writeFile (outDir / "CEC_BF16Add_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16Add_wire_vs_expr" mkBF16AddWireMod mkBF16AddExprMod "out")
  IO.FS.writeFile (outDir / "CEC_BF16MulToFp32_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16MulToFp32_wire_vs_expr" mkBF16MulToFp32WireMod mkBF16MulToFp32ExprMod "out")
  IO.FS.writeFile (outDir / "CEC_FP32Add_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "FP32Add_wire_vs_expr" mkFP32AddWireMod mkFP32AddExprMod "out")
  IO.FS.writeFile (outDir / "CEC_BF16Exp2_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16Exp2_wire_vs_expr" mkBF16Exp2WireMod mkBF16Exp2ExprMod "out")
  IO.FS.writeFile (outDir / "CEC_BF16Rcp_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16Rcp_wire_vs_expr" mkBF16RcpWireMod mkBF16RcpExprMod "out")
  IO.FS.writeFile (outDir / "CEC_BF16MulFromProd_wire_vs_spec.smt2")
    (LambdaHDL.Backend.SMT2.emitModuleEquivCEC "BF16MulFromProd_wire_vs_expr" mkBF16MulFromProdWireMod mkBF16MulFromProdExprMod "out")
  let valuIn : List PortDecl := [
    { name := "op", ty := .bv 8 }, { name := "a", ty := .bv 32 },
    { name := "b", ty := .bv 32 }, { name := "c", ty := .bv 32 }
  ]
  let valuE := LambdaGPU.HDL.valuExpr (.ref (.bv 8) "op") (.ref (.bv 32) "a") (.ref (.bv 32) "b") (.ref (.bv 32) "c")
  IO.FS.writeFile (outDir / "CEC_VALU_opt.smt2")
    (LambdaHDL.Backend.SMT2.emitExprEquivCEC "VALU_vs_opt" valuIn valuE valuE.opt)
  -- Non-vacuity mutant: 1-bit flip in BF16 multiplier output -> Z3 MUST return `sat`!
  let bfIn : List PortDecl := [{ name := "a", ty := .bv 16 }, { name := "b", ty := .bv 16 }]
  let bfM  := LambdaGPU.HDL.BF16.bf16MulExpr (.ref (.bv 16) "a") (.ref (.bv 16) "b")
  IO.FS.writeFile (outDir / "Mutant_CEC_BF16Mul_bug.smt2")
    (LambdaHDL.Backend.SMT2.emitExprEquivCEC "Mutant_BF16Mul_1bit_bug" bfIn bfM (bfM ^^^ .litBV 1#16))

  -- Emit live RTL-level Z3 BMC (16 cycles) + Unbounded k-Induction on extracted GPU TileScoreboardCtrl (+ non-vacuity mutant!)
  IO.FS.writeFile (outDir / "TileScoreboardCtrl_bmc.smt2")
    (LambdaHDL.Backend.SMT2.emitBMC tileScoreboardCtrl 16)
  IO.FS.writeFile (outDir / "TileScoreboardCtrl_kind.smt2")
    (LambdaHDL.Backend.SMT2.emitKInductionStep tileScoreboardCtrl 2)
  IO.FS.writeFile (outDir / "Mutant_TileScoreboardCtrl_bug_bmc.smt2")
    (LambdaHDL.Backend.SMT2.emitBMC tileScoreboardCtrlBuggy 16)

  let hdrPath := outDir / "v2_golden_tests.h"
  IO.FS.writeFile hdrPath buildGoldenHeader
  IO.println s!"[lambda-gpu-gen] Emitted 20 single-core + 2x2 Mesh/SoC golden tests + gpu_soc_csr.h + 9 Z3 CEC + 3 Z3 RTL BMC/k-Ind files"
  IO.println (LambdaHDL.Estimate.reportPPA (pipedTileCore "PipedTileCore") 8)
  IO.println (LambdaHDL.Schedule.reportSchedule (pipedTileCore "PipedTileCore"))
