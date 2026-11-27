import Sparkle

namespace LambdaGPU.Smoke

open Sparkle.Core
open Sparkle.Core.Domain
open Sparkle.Core.Signal

/-- Pure specification of a 32-bit Multiply-Accumulate lane operation. -/
def macSpec (a b acc : BitVec 32) : BitVec 32 :=
  acc + a * b

/-- Sparkle Signal-DSL 32-bit MAC unit. -/
def macUnit {dom : DomainConfig}
    (a b acc : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  acc + a * b

/-- Proof that the Signal-DSL MAC unit matches the pure spec at every cycle. -/
theorem macUnit_eq_spec {dom : DomainConfig}
    (a b acc : Signal dom (BitVec 32)) (t : Nat) :
    (macUnit a b acc).atTime t = macSpec (a.atTime t) (b.atTime t) (acc.atTime t) := by
  rfl

/-- Example arithmetic property proved via Lean's bitvector solver. -/
theorem macSpec_zero_a (b acc : BitVec 32) :
    macSpec 0#32 b acc = acc := by
  unfold macSpec
  bv_decide

/-- Sequential 32-bit accumulator using Sparkle's `Signal.loop`. -/
def macAcc {dom : DomainConfig}
    (en : Signal dom Bool)
    (a b : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  Signal.loop fun acc =>
    let prod := a * b
    let next := acc + prod
    Signal.register 0#32 (Signal.mux en next acc)

end LambdaGPU.Smoke
