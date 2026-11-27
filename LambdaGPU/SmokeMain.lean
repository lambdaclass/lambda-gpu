import LambdaGPU.Smoke

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open LambdaGPU.Smoke

def main : IO Unit := do
  let en  : Signal defaultDomain Bool        := ⟨fun t => t ≥ 1 && t ≤ 4⟩
  let a   : Signal defaultDomain (BitVec 32) := ⟨fun t => BitVec.ofNat 32 t⟩
  let b   : Signal defaultDomain (BitVec 32) := ⟨fun _ => 3#32⟩
  let out := macAcc en a b
  for t in [0:7] do
    IO.println s!"t={t}: acc={(out.atTime t).toNat}"
  let finalVal := (out.atTime 5).toNat
  if finalVal != 30 then
    throw <| IO.userError s!"Expected 30 (3*(1+2+3+4)), got {finalVal}"
  IO.println "lambda-gpu Phase 0 smoke test PASSED!"
