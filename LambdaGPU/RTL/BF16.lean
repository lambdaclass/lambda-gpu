import Sparkle

/-!
# Synthesizable BFloat16 (BF16) ML Arithmetic Unit (`LambdaGPU.RTL.BF16`)

Implements IEEE/Google Brain **BF16** (`1` sign bit, `8` exponent bits, `7` mantissa bits):
- Same dynamic range as FP32 (`10^-38 .. 3.4×10^38`)
- Tiny `8×8` significand multiplier (maps cleanly to 1 FPGA DSP slice or tiny LUTs!)
- Exact pure Lean specification + synthesizable Sparkle Signal-DSL implementation
  for `bf16Mul` (BF16 × BF16 → BF16, flush-to-zero subnormals, truncate/RTZ) and
  `bf16ToFp32` / `fp32ToBf16` conversion!
-/

namespace LambdaGPU.RTL.BF16

open Sparkle.Core.Domain
open Sparkle.Core.Signal

/-- Pure specification: lossless widening `BF16 → FP32` (`x ++ 0#16`). -/
@[inline] def bf16ToFp32Spec (x : BitVec 16) : BitVec 32 :=
  x ++ 0#16

/-- Pure specification: truncation `FP32 → BF16` (`extractLsb' 16 16 x`). -/
@[inline] def fp32ToBf16Spec (x : BitVec 32) : BitVec 16 :=
  BitVec.extractLsb' 16 16 x

/-- Pure specification of BF16 multiplication (`a * b`, FTZ subnormals, RTZ). -/
def bf16MulSpec (a b : BitVec 16) : BitVec 16 :=
  let sA := BitVec.extractLsb' 15 1 a
  let sB := BitVec.extractLsb' 15 1 b
  let eA := BitVec.extractLsb' 7 8 a
  let eB := BitVec.extractLsb' 7 8 b
  let mA := BitVec.extractLsb' 0 7 a
  let mB := BitVec.extractLsb' 0 7 b
  let sOut := sA ^^^ sB
  let isZero := (eA == 0#8) || (eB == 0#8)
  -- Implicit leading 1: 8-bit significands -> 16-bit product in [1.0, 4.0) (bit 15 or bit 14 set)
  let sigA : BitVec 16 := 0#8 ++ (1#1 ++ mA)
  let sigB : BitVec 16 := 0#8 ++ (1#1 ++ mB)
  let prod : BitVec 16 := sigA * sigB
  let normShift := BitVec.extractLsb' 15 1 prod == 1#1
  let mOut : BitVec 7 :=
    if normShift then BitVec.extractLsb' 8 7 prod
    else BitVec.extractLsb' 7 7 prod
  -- Exponent in 10-bit signed arithmetic: eA + eB - 127 + (if normShift then 1 else 0)
  let eSum : BitVec 10 := (0#2 ++ eA) + (0#2 ++ eB) + (if normShift then 1#10 else 0#10)
  let underflow := BitVec.ult eSum 128#10
  let eUnbiased : BitVec 10 := eSum - 127#10
  let overflow := BitVec.ule 255#10 eUnbiased
  if isZero || underflow then sOut ++ 0#15
  else if overflow then sOut ++ 0xFF#8 ++ 0#7
  else sOut ++ BitVec.extractLsb' 0 8 eUnbiased ++ mOut

/-- Synthesizable Sparkle Signal-DSL BF16 multiplier. -/
def bf16MulSig {dom : DomainConfig}
    (a b : Signal dom (BitVec 16)) : Signal dom (BitVec 16) :=
  let sA := a.map (BitVec.extractLsb' 15 1 ·)
  let sB := b.map (BitVec.extractLsb' 15 1 ·)
  let eA := a.map (BitVec.extractLsb' 7 8 ·)
  let eB := b.map (BitVec.extractLsb' 7 8 ·)
  let mA := a.map (BitVec.extractLsb' 0 7 ·)
  let mB := b.map (BitVec.extractLsb' 0 7 ·)
  let sOut := sA ^^^ sB
  let isZero := (eA === (0#8 : BitVec 8)) ||| (eB === (0#8 : BitVec 8))
  let sigA : Signal dom (BitVec 16) := (0#8 : BitVec 8) ++ ((1#1 : BitVec 1) ++ mA)
  let sigB : Signal dom (BitVec 16) := (0#8 : BitVec 8) ++ ((1#1 : BitVec 1) ++ mB)
  let prod := sigA * sigB
  let normShift := (prod.map (BitVec.extractLsb' 15 1 ·)) === (1#1 : BitVec 1)
  let mOut := Signal.mux normShift
    (prod.map (BitVec.extractLsb' 8 7 ·))
    (prod.map (BitVec.extractLsb' 7 7 ·))
  let eA10 : Signal dom (BitVec 10) := (0#2 : BitVec 2) ++ eA
  let eB10 : Signal dom (BitVec 10) := (0#2 : BitVec 2) ++ eB
  let normInc := Signal.mux normShift (Signal.lit dom 1#10) (Signal.lit dom 0#10)
  let eSum := eA10 + eB10 + normInc
  let underflow := Signal.ult eSum (Signal.lit dom 128#10)
  let eUnbiased := eSum - (127#10 : BitVec 10)
  let overflow := Signal.mux (Signal.ult eUnbiased (Signal.lit dom 255#10))
    (Signal.lit dom false) (Signal.lit dom true)
  let zeroRes : Signal dom (BitVec 16) := sOut ++ (0#15 : BitVec 15)
  let infRes  : Signal dom (BitVec 16) := sOut ++ (0x7F80#15 : BitVec 15)
  let normRes : Signal dom (BitVec 16) := sOut ++ (eUnbiased.map (BitVec.extractLsb' 0 8 ·)) ++ mOut
  Signal.mux (isZero ||| underflow) zeroRes (Signal.mux overflow infRes normRes)

end LambdaGPU.RTL.BF16
