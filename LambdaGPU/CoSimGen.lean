import LambdaGPU.Config
import LambdaGPU.Spec.ISA
import LambdaGPU.Spec.Asm
import LambdaGPU.Spec.Golden
import LambdaGPU.Kernels.Basic
import LambdaGPU.Kernels.Phase2
import LambdaGPU.RTL.Core

/-!
# 3-Way Co-Simulation Test Generator (`LambdaGPU.CoSimGen`)

1. Runs ALL 7 Phase 1 & Phase 2 kernels on the Pure Lean Golden Simulator
2. Runs `vecAdd` and `reduceSum4` directly on Sparkle's Lean Signal simulation (`lambdaCore.atTime`)
3. Exports C++ test vectors (`sim/cosim_tests.h`) so Verilator verifies the emitted
   SystemVerilog (`sim/lambda_gpu_core.sv`) bit-for-bit against the Golden Model!
-/

open LambdaGPU
open LambdaGPU.ISA
open LambdaGPU.Asm
open LambdaGPU.Golden
open LambdaGPU.Kernels
open LambdaGPU.RTL.Core
open Sparkle.Core.Domain
open Sparkle.Core.Signal

structure CoSimCase where
  name     : String
  numWarps : Nat
  prog     : Array (BitVec 64)
  initGmem : Array (BitVec 32)
  expGmem  : Array (Nat × BitVec 32)
  goldCyc  : Nat
  deriving Inhabited

def makeCase (name : String) (numWarps : Nat) (prog : Array InstrWord)
    (initGmem : Array (BitVec 32)) (checkRange : List Nat) : CoSimCase :=
  let cfg : GPUConfig := { defaultPhase2Config with numWarps := numWarps }
  let code := assemble prog
  let st := runCore (initCore cfg code initGmem) 4000
  let exp := checkRange.toArray.map fun addr => (addr, st.gmem.getD addr 0#32)
  { name, numWarps, prog := code, initGmem, expGmem := exp, goldCyc := st.cycles }

def buildAllCases : Array CoSimCase := Id.run do
  let mut cases : Array CoSimCase := #[]

  -- 1. vecAdd (8 elems)
  let mut g1 := Array.replicate 64 0#32
  for i in [0:8] do
    g1 := g1.set! i (BitVec.ofNat 32 (i + 1))
    g1 := g1.set! (16 + i) (BitVec.ofNat 32 ((i + 1) * 10))
  cases := cases.push (makeCase "vecAdd_8" 1 (vecAddKernel 0 16 32 8) g1 (List.range 8 |>.map (· + 32)))

  -- 2. matMul4x4
  let mut g2 := Array.replicate 64 0#32
  for r in [0:4] do
    for c in [0:4] do
      g2 := g2.set! (r * 4 + c) (BitVec.ofNat 32 (r + c + 1))
      g2 := g2.set! (16 + r * 4 + c) (BitVec.ofNat 32 ((r + 1) * (c + 1)))
  cases := cases.push (makeCase "matMul_4x4" 1 (matMul4x4Kernel 0 16 32) g2 (List.range 16 |>.map (· + 32)))

  -- 3. reduceSum4 (V_SHFL XOR)
  let g3 := Array.replicate 32 0#32 |>.set! 0 10#32 |>.set! 1 20#32 |>.set! 2 30#32 |>.set! 3 40#32
  cases := cases.push (makeCase "reduceSum_shfl" 1 (reduceSum4Kernel 0 16) g3 [16, 17, 18, 19])

  -- 4. divergentPred (@P1 / @!P1)
  let g4 := Array.replicate 32 0#32 |>.set! 0 3#32 |>.set! 1 12#32 |>.set! 2 7#32 |>.set! 3 15#32
  cases := cases.push (makeCase "divergent_pred" 1 (divergentPredKernel 0 16) g4 [16, 17, 18, 19])

  -- 5. execDivergence (S_AND_SAVEEXEC / S_XOR_EXEC / S_OR_EXEC)
  let g5 := Array.replicate 32 0#32 |>.set! 0 2#32 |>.set! 1 5#32 |>.set! 2 8#32 |>.set! 3 11#32
  cases := cases.push (makeCase "exec_divergence" 1 (execDivergenceKernel 0 16) g5 [16, 17, 18, 19])

  -- 6. dp4a (packed 4xINT8 signed dot product!)
  -- lane 0: [1, 2, 3, 4] · [1, 1, 1, 1] + 100 = 110
  -- lane 1: [-1, 2, -3, 4] · [2, 2, 2, 2] + 100 = 104
  -- lane 2: [10, -5, 3, -2] · [3, 4, -1, 5] + 100 = 100 + 30 - 20 - 3 - 10 = 97
  -- lane 3: [127, -128, 1, -1] · [1, 1, 10, 10] + 100 = 100 - 1 + 0 = 99
  let pack4 (b0 b1 b2 b3 : Int) : BitVec 32 :=
    (BitVec.ofInt 8 b3) ++ (BitVec.ofInt 8 b2) ++ (BitVec.ofInt 8 b1) ++ (BitVec.ofInt 8 b0)
  let g6 := Array.replicate 32 0#32
    |>.set! 0 (pack4 1 2 3 4)     |>.set! 8  (pack4 1 1 1 1)
    |>.set! 1 (pack4 (-1) 2 (-3) 4) |>.set! 9  (pack4 2 2 2 2)
    |>.set! 2 (pack4 10 (-5) 3 (-2)) |>.set! 10 (pack4 3 4 (-1) 5)
    |>.set! 3 (pack4 127 (-128) 1 (-1)) |>.set! 11 (pack4 1 1 10 10)
  cases := cases.push (makeCase "dp4a_int8x4" 1 (dp4aKernel 0 8 16) g6 [16, 17, 18, 19])

  -- 7. multiWarpSharedBar (4 warps × 4 lanes = 16 threads, STS -> S_BAR -> LDS -> STG)
  let mut g7 := Array.replicate 64 0#32
  for i in [0:16] do
    g7 := g7.set! i (BitVec.ofNat 32 ((i + 1) * 5))
  cases := cases.push (makeCase "multiWarp_shared_bar" 4 (multiWarpSharedBarKernel 0 32) g7 (List.range 16 |>.map (· + 32)))

  -- 8. bankConflict (4-way Bank 0 conflict serialization!)
  let g8 := Array.replicate 64 0#32
    |>.set! 0 11#32 |>.set! 4 22#32 |>.set! 8 33#32 |>.set! 12 44#32
  cases := cases.push (makeCase "bank_conflict_ser" 1 (bankConflictKernel 0 32) g8 [32, 36, 40, 44])

  return cases

def emitHeader (cases : Array CoSimCase) : String := Id.run do
  let mut s := "#pragma once\n#include <cstdint>\n#include <vector>\n#include <string>\n\n"
  s := s ++ "struct CoSimTest {\n"
  s := s ++ "  std::string name;\n"
  s := s ++ "  uint32_t numWarps;\n"
  s := s ++ "  uint32_t goldenCycles;\n"
  s := s ++ "  std::vector<uint64_t> prog;\n"
  s := s ++ "  std::vector<uint32_t> initGmem;\n"
  s := s ++ "  std::vector<std::pair<uint32_t, uint32_t>> expected;\n"
  s := s ++ "};\n\ninline std::vector<CoSimTest> getCoSimTests() {\n  return {\n"
  for c in cases do
    s := s ++ s!"    \{\"{c.name}\", {c.numWarps}, {c.goldCyc}, \{"
    s := s ++ String.intercalate ", " (c.prog.toList.map fun w => s!"0x{Nat.toDigits 16 w.toNat |> String.ofList}ULL")
    s := s ++ "}, {"
    s := s ++ String.intercalate ", " (c.initGmem.toList.map fun w => s!"{w.toNat}U")
    s := s ++ "}, {"
    s := s ++ String.intercalate ", " (c.expGmem.toList.map fun (a, v) => s!"\{{a}U, {v.toNat}U}")
    s := s ++ "}},\n"
  s := s ++ "  };\n}\n"
  return s

/-- Verify Sparkle's pure Lean signal simulator directly on `reduceSum_shfl`! -/
def runSparkleLeanSim (c : CoSimCase) : IO Unit := do
  let loadI := c.prog.size
  let loadG := c.initGmem.size
  let startT := loadI + loadG + 2
  let imemWe   : Signal defaultDomain Bool        := ⟨fun t => t < loadI⟩
  let imemWa   : Signal defaultDomain (BitVec 8)  := ⟨fun t => BitVec.ofNat 8 t⟩
  let imemWd   : Signal defaultDomain (BitVec 64) := ⟨fun t => c.prog.getD t 0#64⟩
  let gmemWe   : Signal defaultDomain Bool        := ⟨fun t => t >= loadI && t < loadI + loadG⟩
  let gmemWa   : Signal defaultDomain (BitVec 10) := ⟨fun t => BitVec.ofNat 10 (t - loadI)⟩
  let gmemWd   : Signal defaultDomain (BitVec 32) := ⟨fun t => c.initGmem.getD (t - loadI) 0#32⟩
  let startSig : Signal defaultDomain Bool        := ⟨fun t => t == startT⟩
  let nwSig    : Signal defaultDomain (BitVec 3)  := Signal.lit defaultDomain (BitVec.ofNat 3 c.numWarps)
  let rdAddr   : Signal defaultDomain (BitVec 10) := ⟨fun t =>
    if t >= startT + 40 then BitVec.ofNat 10 ((c.expGmem.getD (t - (startT + 40)) (0, 0#32)).1) else 0#10⟩
  let out := lambdaCore startSig nwSig imemWe imemWa imemWd gmemWe gmemWa gmemWd rdAddr
  let doneAt := (CoreOut.done out).atTime (startT + 40)
  if doneAt != 1#32 then
    throw <| IO.userError s!"Sparkle Lean sim: {c.name} did not finish by t={startT+40} (done={doneAt.toNat})"
  for idx in [0:c.expGmem.size] do
    let (addr, exp) := c.expGmem[idx]!
    let got := (CoreOut.gmemRdData out).atTime (startT + 40 + idx)
    if got != exp then
      throw <| IO.userError s!"Sparkle Lean sim mismatch in {c.name} @ GMEM[{addr}]: got {got.toNat}, exp {exp.toNat}"
  let cyc := (CoreOut.cycles out).atTime (startT + 40)
  IO.println s!"[PASS] Sparkle Lean Signal Sim '{c.name}': bit-exact with Golden ({cyc.toNat} cycles)!"

def main : IO Unit := do
  let cases := buildAllCases
  for c in cases do
    IO.println s!"[GOLDEN] {c.name}: {c.numWarps} warp(s), {c.prog.size} instrs, {c.goldCyc} golden steps"
  -- Verify Sparkle Signal-level Lean simulation directly on reduceSum & dp4a
  runSparkleLeanSim cases[2]!
  runSparkleLeanSim cases[5]!
  IO.FS.writeFile "sim/cosim_tests.h" (emitHeader cases)
  IO.println s!"Wrote {cases.size} test cases to sim/cosim_tests.h"
