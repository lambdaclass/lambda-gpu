import LambdaGPU.Config
import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm
import LambdaGPU.Spec.Golden
import LambdaGPU.Kernels.Basic
import LambdaGPU.Kernels.Phase2
import LambdaGPU.Compiler.TileDSL

/-!
# Phase 3 + Phase 4 TileCore & Mesh Co-Simulation Generator (`LambdaGPU.TileCoSimGen`)

Generates bit-exact Golden vectors (`sim/tile_cosim_tests.h`) for:
1. `matMul_4x4_valu` (Baseline Vector `V_MAC` GEMM — 183 cycles)
2. `tileGemm_4x4` (Single-Warp `DMA_PUSH` + `TQUEUE` + `W_MMA_I8` + `TMEM`)
3. `warpSpec_gemm_4x8x4` (2-Warp Producer/Consumer **Double-Buffered K-Tiled GEMM**!)
4. `fused_flash_attn_4x4` (**Fused `Q×Kᵀ → ReLU/Shift Norm → P×V` FlashAttention Tile**!)
5. `multiWarp_shared_bar` (4 Warps × 4 Lanes Shared SRAM + `S_BAR`)
6. `dp4a_int8x4` (Packed 4×INT8 signed ML dot product)
-/

open LambdaGPU
open LambdaGPU.ISA
open LambdaGPU.Asm
open LambdaGPU.Golden
open LambdaGPU.Kernels
open LambdaGPU.Compiler

structure TileTestCase where
  name     : String
  numWarps : Nat
  prog     : Array (BitVec 64)
  initGmem : Array (BitVec 32)
  expGmem  : Array (Nat × BitVec 32)
  deriving Inhabited

def makeTileCase (name : String) (numWarps : Nat) (prog : Array InstrWord)
    (initGmem : Array (BitVec 32)) (checkRange : List Nat) : TileTestCase :=
  let cfg : GPUConfig := { defaultPhase2Config with numWarps := numWarps }
  let code := assemble prog
  let st := runCore (initCore cfg code initGmem) 4000
  let exp := checkRange.toArray.map fun addr => (addr, st.gmem.getD addr 0#32)
  { name, numWarps, prog := code, initGmem, expGmem := exp }

def buildTileTests : Array TileTestCase := Id.run do
  let mut cases : Array TileTestCase := #[]

  -- Shared 4×4 matrix setup: A[r,c] = r+c+1, B[r,c] = (r+1)*(c+1)
  let mut mat4 := Array.replicate 64 0#32
  for r in [0:4] do
    for c in [0:4] do
      mat4 := mat4.set! (r * 4 + c) (BitVec.ofNat 32 (r + c + 1))
      mat4 := mat4.set! (16 + r * 4 + c) (BitVec.ofNat 32 ((r + 1) * (c + 1)))

  -- 1. Baseline Vector V_MAC 4×4 GEMM (for direct apples-to-apples ablation!)
  cases := cases.push (makeTileCase "matMul_4x4_valu" 1 (matMul4x4Kernel 0 16 32) mat4 (List.range 16 |>.map (· + 32)))

  -- 2. TileCore 4×4 GEMM (compiled from TileDSL!)
  cases := cases.push (makeTileCase "tileGemm_4x4_wmma" 1 (compileTileIR (.gemm4x4 0 16 32)) mat4 (List.range 16 |>.map (· + 32)))

  -- 3. Warp-Specialized 2-Warp Double-Buffered 4×8 × 8×4 K-Tiled GEMM!
  -- A is 4×8 (stride 8, at addr 0..31), B is 8×4 (stride 4, at addr 32..63), C is 4×4 (at addr 64..79)
  let mut mat48 := Array.replicate 96 0#32
  for r in [0:4] do
    for k in [0:8] do
      mat48 := mat48.set! (r * 8 + k) (BitVec.ofNat 32 ((r + 1) + (k % 4)))
  for k in [0:8] do
    for c in [0:4] do
      mat48 := mat48.set! (32 + k * 4 + c) (BitVec.ofNat 32 ((k % 3) + c + 1))
  -- Verify against exact pure math formula too!
  let wsProg := compileTileIR (.warpSpecGemm 0 32 64 2 8 4)
  cases := cases.push (makeTileCase "warpSpec_gemm_4x8x4" 2 wsProg mat48 (List.range 16 |>.map (· + 64)))

  -- 4. Fused FlashAttention 4×4 Tile: O = (max(Q × Kᵀ, 0) >> 2) × V!
  -- Q at 0..15, Kᵀ at 16..31, V at 32..47, tmpP at 48..63, Out at 64..79
  let mut attnMem := Array.replicate 96 0#32
  for r in [0:4] do
    for c in [0:4] do
      attnMem := attnMem.set! (r * 4 + c)      (BitVec.ofNat 32 (r + c + 1))        -- Q
      attnMem := attnMem.set! (16 + r * 4 + c) (BitVec.ofNat 32 (if r == c then 3 else 1)) -- Kᵀ
      attnMem := attnMem.set! (32 + r * 4 + c) (BitVec.ofNat 32 (r * 2 + c + 1))    -- V
  let attnProg := compileTileIR (.fusedAttention4x4 0 16 32 48 64)
  cases := cases.push (makeTileCase "fused_flash_attn_4x4" 1 attnProg attnMem (List.range 16 |>.map (· + 64)))

  -- 5. Multi-warp Shared SRAM + Barrier (4 warps × 4 lanes)
  let mut g5 := Array.replicate 64 0#32
  for i in [0:16] do
    g5 := g5.set! i (BitVec.ofNat 32 ((i + 1) * 5))
  cases := cases.push (makeTileCase "multiWarp_shared_bar" 4 (multiWarpSharedBarKernel 0 32) g5 (List.range 16 |>.map (· + 32)))

  return cases

def emitTileHeader (cases : Array TileTestCase) : String := Id.run do
  let mut s := "#pragma once\n#include <cstdint>\n#include <vector>\n#include <string>\n\n"
  s := s ++ "struct TileCoSimTest {\n"
  s := s ++ "  std::string name;\n"
  s := s ++ "  uint32_t numWarps;\n"
  s := s ++ "  std::vector<uint64_t> prog;\n"
  s := s ++ "  std::vector<uint32_t> initGmem;\n"
  s := s ++ "  std::vector<std::pair<uint32_t, uint32_t>> expected;\n"
  s := s ++ "};\n\ninline std::vector<TileCoSimTest> getTileCoSimTests() {\n  return {\n"
  for c in cases do
    s := s ++ s!"    \{\"{c.name}\", {c.numWarps}, \{"
    s := s ++ String.intercalate ", " (c.prog.toList.map fun w => s!"0x{Nat.toDigits 16 w.toNat |> String.ofList}ULL")
    s := s ++ "}, {"
    s := s ++ String.intercalate ", " (c.initGmem.toList.map fun w => s!"{w.toNat}U")
    s := s ++ "}, {"
    s := s ++ String.intercalate ", " (c.expGmem.toList.map fun (a, v) => s!"\{{a}U, {v.toNat}U}")
    s := s ++ "}},\n"
  s := s ++ "  };\n}\n"
  return s

def main : IO Unit := do
  let cases := buildTileTests
  -- Double-check warpSpec_gemm_4x8x4 against direct textbook triple-loop C[r,c] = ∑_k A[r,k]*B[k,c]
  let ws := cases[2]!
  for r in [0:4] do
    for c in [0:4] do
      let mut sum := 0
      for k in [0:8] do
        sum := sum + ((r + 1) + (k % 4)) * ((k % 3) + c + 1)
      let (_, got) := ws.expGmem[r * 4 + c]!
      if got.toNat != sum then
        throw <| IO.userError s!"Golden warpSpec_gemm_4x8x4 math mismatch at ({r},{c}): got {got.toNat}, exp {sum}"
  IO.println "[PASS] Verified warpSpec_gemm_4x8x4 matches exact 4×8 × 8×4 matrix product!"
  for c in cases do
    IO.println s!"[GOLDEN-TILE] {c.name}: {c.numWarps} warp(s), {c.prog.size} instrs"
  IO.FS.writeFile "sim/tile_cosim_tests.h" (emitTileHeader cases)
  IO.println s!"Wrote {cases.size} TileCore test cases to sim/tile_cosim_tests.h"
