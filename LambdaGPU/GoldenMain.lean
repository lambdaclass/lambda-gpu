import LambdaGPU.Kernels.Basic
import LambdaGPU.Proofs.CodecProofs

open LambdaGPU
open LambdaGPU.ISA
open LambdaGPU.Asm
open LambdaGPU.Golden
open LambdaGPU.Kernels

def testVecAdd : IO Unit := do
  let prog := assemble (vecAddKernel 0 16 32 8)
  let mut gmem := Array.replicate 64 0#32
  for i in [0:8] do
    gmem := gmem.set! i (BitVec.ofNat 32 (i + 1))
    gmem := gmem.set! (16 + i) (BitVec.ofNat 32 ((i + 1) * 10))
  let st := runCore (initCore defaultPhase1Config prog gmem) 500
  for i in [0:8] do
    let got := (st.gmem[32 + i]!).toNat
    let exp := (i + 1) * 11
    if got != exp then
      throw <| IO.userError s!"vecAdd mismatch at {i}: got {got}, expected {exp}"
  IO.println s!"[PASS] Golden vecAdd (8 elements, {st.cycles} cycles)"

def testMatMul4x4 : IO Unit := do
  let prog := assemble (matMul4x4Kernel 0 16 32)
  -- A[r, c] = r + c + 1, B[r, c] = (r + 1) * (c + 1)
  let mut gmem := Array.replicate 64 0#32
  for r in [0:4] do
    for c in [0:4] do
      gmem := gmem.set! (r * 4 + c) (BitVec.ofNat 32 (r + c + 1))
      gmem := gmem.set! (16 + r * 4 + c) (BitVec.ofNat 32 ((r + 1) * (c + 1)))
  let st := runCore (initCore defaultPhase1Config prog gmem) 2000
  for r in [0:4] do
    for c in [0:4] do
      let mut exp := 0
      for kk in [0:4] do
        exp := exp + (r + kk + 1) * ((kk + 1) * (c + 1))
      let got := (st.gmem[32 + r * 4 + c]!).toNat
      if got != exp then
        throw <| IO.userError s!"matMul4x4 mismatch at ({r},{c}): got {got}, expected {exp}"
  IO.println s!"[PASS] Golden matMul4x4 (V_MAC + scalar broadcast, {st.cycles} cycles)"

def testReduceSum4 : IO Unit := do
  let prog := assemble (reduceSum4Kernel 0 16)
  let mut gmem := Array.replicate 32 0#32
  gmem := gmem.set! 0 10#32 |>.set! 1 20#32 |>.set! 2 30#32 |>.set! 3 40#32
  let st := runCore (initCore defaultPhase1Config prog gmem) 200
  for i in [0:4] do
    let got := (st.gmem[16 + i]!).toNat
    if got != 100 then
      throw <| IO.userError s!"reduceSum4 mismatch at lane {i}: got {got}, expected 100"
  IO.println s!"[PASS] Golden reduceSum4 (V_SHFL XOR, {st.cycles} cycles)"

def testDivergentPred : IO Unit := do
  let prog := assemble (divergentPredKernel 0 16)
  let mut gmem := Array.replicate 32 0#32
  gmem := gmem.set! 0 3#32 |>.set! 1 12#32 |>.set! 2 7#32 |>.set! 3 15#32
  let st := runCore (initCore defaultPhase1Config prog gmem) 200
  let expected := #[6, 32, 14, 35]
  for i in [0:4] do
    let got := (st.gmem[16 + i]!).toNat
    if got != expected[i]! then
      throw <| IO.userError s!"divergentPred mismatch at lane {i}: got {got}, expected {expected[i]!}"
  IO.println s!"[PASS] Golden divergentPred (@P1 / @!P1 branchless, {st.cycles} cycles)"

def testTileGemm4x4 : IO Unit := do
  let prog := assemble (tileGemm4x4Kernel 0 16 32)
  let mut gmem := Array.replicate 64 0#32
  for r in [0:4] do
    for c in [0:4] do
      gmem := gmem.set! (r * 4 + c) (BitVec.ofNat 32 (r + c + 1))
      gmem := gmem.set! (16 + r * 4 + c) (BitVec.ofNat 32 ((r + 1) * (c + 1)))
  let st := runCore (initCore defaultPhase1Config prog gmem) 200
  for r in [0:4] do
    for c in [0:4] do
      let mut exp := 0
      for kk in [0:4] do
        exp := exp + (r + kk + 1) * ((kk + 1) * (c + 1))
      let got := (st.gmem[32 + r * 4 + c]!).toNat
      if got != exp then
        throw <| IO.userError s!"tileGemm4x4 mismatch at ({r},{c}): got {got}, expected {exp}"
  IO.println s!"[PASS] Golden tileGemm4x4 (DMA_PUSH + TQUEUE + W_MMA + TMEM, ONLY {st.cycles} cycles!)"

def main : IO Unit := do
  testVecAdd
  testMatMul4x4
  testReduceSum4
  testDivergentPred
  testTileGemm4x4
  IO.println "ALL λISA-64 Golden Spec Tests PASSED!"
