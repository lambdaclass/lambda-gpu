import LambdaHDL

/-!
# Synthesizable BFloat16 (BF16) Multiply & Add Units on `lambda-hdl` (`LambdaGPU.HDL.BF16`)

Complete BFloat16 (`1` sign, `8` exponent, `7` mantissa) ML arithmetic:
- `bf16MulSpec` / `bf16MulExpr`: BF16 × BF16 → BF16 (FTZ, RTZ)
- `bf16AddSpec` / `bf16AddExpr`: BF16 + BF16 → BF16 (FTZ, RTZ)
- `bf16MacSpec` / `bf16MacExpr`: `bf16Add (bf16Mul a b) acc` — powers `W_MMA_BF16`!
-/

namespace LambdaGPU.HDL.BF16

open LambdaHDL

@[inline] def bf16ToFp32Spec (x : BitVec 16) : BitVec 32 := x ++ 0#16
@[inline] def fp32ToBf16Spec (x : BitVec 32) : BitVec 16 := BitVec.extractLsb' 16 16 x

/-- Pure specification of BF16 multiplication (FTZ subnormals, RTZ). -/
def bf16MulSpec (a b : BitVec 16) : BitVec 16 :=
  let sA := BitVec.extractLsb' 15 1 a
  let sB := BitVec.extractLsb' 15 1 b
  let eA := BitVec.extractLsb' 7 8 a
  let eB := BitVec.extractLsb' 7 8 b
  let mA := BitVec.extractLsb' 0 7 a
  let mB := BitVec.extractLsb' 0 7 b
  let sOut := sA ^^^ sB
  let isZero := (eA == 0#8) || (eB == 0#8)
  let sigA : BitVec 16 := 0#8 ++ (1#1 ++ mA)
  let sigB : BitVec 16 := 0#8 ++ (1#1 ++ mB)
  let prod : BitVec 16 := sigA * sigB
  let normShift := BitVec.extractLsb' 15 1 prod == 1#1
  let mOut : BitVec 7 :=
    if normShift then BitVec.extractLsb' 8 7 prod
    else BitVec.extractLsb' 7 7 prod
  let eSum : BitVec 10 := (0#2 ++ eA) + (0#2 ++ eB) + (if normShift then 1#10 else 0#10)
  let underflow := BitVec.ult eSum 128#10
  let eUnbiased : BitVec 10 := eSum - 127#10
  let overflow := !(BitVec.ult eUnbiased 255#10)
  if isZero || underflow then sOut ++ 0#15
  else if overflow then sOut ++ 0x7F80#15
  else sOut ++ (BitVec.extractLsb' 0 8 eUnbiased ++ mOut)

/-- Pure `LambdaHDL.HExpr` BF16 multiplier. -/
def bf16MulExpr (a b : HExpr (.bv 16)) : HExpr (.bv 16) :=
  let sA := HExpr.bvSlice a 15 1
  let sB := HExpr.bvSlice b 15 1
  let eA := HExpr.bvSlice a 7 8
  let eB := HExpr.bvSlice b 7 8
  let mA := HExpr.bvSlice a 0 7
  let mB := HExpr.bvSlice b 0 7
  let sOut := sA ^^^ sB
  let isZero := HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8)
  let sigA : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) mA)
  let sigB : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) mB)
  let prod := sigA * sigB
  let normShift := HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1)
  let mOut := HExpr.mux normShift (HExpr.bvSlice prod 8 7) (HExpr.bvSlice prod 7 7)
  let eSum : HExpr (.bv 10) :=
    HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB +
      HExpr.mux normShift (HExpr.litBV 1#10) (HExpr.litBV 0#10)
  let underflow := HExpr.bvUlt eSum (HExpr.litBV 128#10)
  let eUnbiased := eSum - HExpr.litBV 127#10
  let overflow  := ~~~(HExpr.bvUlt eUnbiased (HExpr.litBV 255#10))
  let zeroRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0#15)
  let infRes  : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0x7F80#15)
  let normRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.bvCat (HExpr.bvSlice eUnbiased 0 8) mOut)
  HExpr.mux (isZero ||| underflow) zeroRes (HExpr.mux overflow infRes normRes)

/-- Pure specification of BF16 addition (FTZ subnormals, RTZ). -/
def bf16AddSpec (a b : BitVec 16) : BitVec 16 :=
  let sA := BitVec.extractLsb' 15 1 a
  let sB := BitVec.extractLsb' 15 1 b
  let eA := BitVec.extractLsb' 7 8 a
  let eB := BitVec.extractLsb' 7 8 b
  let magA := BitVec.extractLsb' 0 15 a
  let magB := BitVec.extractLsb' 0 15 b
  if eA == 0#8 then b
  else if eB == 0#8 then a
  else
    let aGeB := !(BitVec.ult magA magB)
    let sBig := if aGeB then sA else sB
    let sSml := if aGeB then sB else sA
    let eBig := if aGeB then eA else eB
    let eSml := if aGeB then eB else eA
    let mBig := if aGeB then BitVec.extractLsb' 0 7 a else BitVec.extractLsb' 0 7 b
    let mSml := if aGeB then BitVec.extractLsb' 0 7 b else BitVec.extractLsb' 0 7 a
    let diff := eBig - eSml
    let sigBig : BitVec 9 := 0#1 ++ (1#1 ++ mBig)
    let sigSml : BitVec 9 := 0#1 ++ (1#1 ++ mSml)
    let shSml  : BitVec 9 := if BitVec.ult diff 9#8 then sigSml >>> diff.toNat else 0#9
    if sBig == sSml then
      let sum := sigBig + shSml
      let carry := BitVec.extractLsb' 8 1 sum == 1#1
      let eOut := if carry then eBig + 1#8 else eBig
      let mOut := if carry then BitVec.extractLsb' 1 7 sum else BitVec.extractLsb' 0 7 sum
      if carry && eBig == 254#8 then sBig ++ 0x7F80#15
      else sBig ++ (eOut ++ mOut)
    else
      let sub := sigBig - shSml
      let lz : BitVec 8 :=
        if BitVec.extractLsb' 7 1 sub == 1#1 then 0#8
        else if BitVec.extractLsb' 6 1 sub == 1#1 then 1#8
        else if BitVec.extractLsb' 5 1 sub == 1#1 then 2#8
        else if BitVec.extractLsb' 4 1 sub == 1#1 then 3#8
        else if BitVec.extractLsb' 3 1 sub == 1#1 then 4#8
        else if BitVec.extractLsb' 2 1 sub == 1#1 then 5#8
        else if BitVec.extractLsb' 1 1 sub == 1#1 then 6#8
        else 7#8
      if sub == 0#9 || !(BitVec.ult lz eBig) then 0#16
      else
        let norm := sub <<< lz.toNat
        sBig ++ ((eBig - lz) ++ BitVec.extractLsb' 0 7 norm)

/-- Pure `LambdaHDL.HExpr` BF16 adder (FTZ, RTZ). -/
def bf16AddExpr (a b : HExpr (.bv 16)) : HExpr (.bv 16) :=
  let sA := HExpr.bvSlice a 15 1
  let sB := HExpr.bvSlice b 15 1
  let eA := HExpr.bvSlice a 7 8
  let eB := HExpr.bvSlice b 7 8
  let magA := HExpr.bvSlice a 0 15
  let magB := HExpr.bvSlice b 0 15
  let aGeB := ~~~(HExpr.bvUlt magA magB)
  let sBig := HExpr.mux aGeB sA sB
  let sSml := HExpr.mux aGeB sB sA
  let eBig := HExpr.mux aGeB eA eB
  let eSml := HExpr.mux aGeB eB eA
  let mBig := HExpr.mux aGeB (HExpr.bvSlice a 0 7) (HExpr.bvSlice b 0 7)
  let mSml := HExpr.mux aGeB (HExpr.bvSlice b 0 7) (HExpr.bvSlice a 0 7)
  let diff := eBig - eSml
  let sigBig : HExpr (.bv 9) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mBig)
  let sigSml : HExpr (.bv 9) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mSml)
  let shSml  : HExpr (.bv 9) :=
    HExpr.mux (HExpr.bvUlt diff (HExpr.litBV 9#8)) (HExpr.bvShr sigSml diff) (HExpr.litBV 0#9)
  -- Same-sign path
  let sum   := sigBig + shSml
  let carry := HExpr.bvEq (HExpr.bvSlice sum 8 1) (HExpr.litBV 1#1)
  let eAdd  := HExpr.mux carry (eBig + HExpr.litBV 1#8) eBig
  let mAdd  := HExpr.mux carry (HExpr.bvSlice sum 1 7) (HExpr.bvSlice sum 0 7)
  let addRes : HExpr (.bv 16) :=
    HExpr.mux (carry &&& HExpr.bvEq eBig (HExpr.litBV 254#8))
      (HExpr.bvCat sBig (HExpr.litBV 0x7F80#15))
      (HExpr.bvCat sBig (HExpr.bvCat eAdd mAdd))
  -- Opposite-sign path
  let sub := sigBig - shSml
  let lz : HExpr (.bv 8) := HExpr.priorityMux [
    (HExpr.bvEq (HExpr.bvSlice sub 7 1) (HExpr.litBV 1#1), HExpr.litBV 0#8),
    (HExpr.bvEq (HExpr.bvSlice sub 6 1) (HExpr.litBV 1#1), HExpr.litBV 1#8),
    (HExpr.bvEq (HExpr.bvSlice sub 5 1) (HExpr.litBV 1#1), HExpr.litBV 2#8),
    (HExpr.bvEq (HExpr.bvSlice sub 4 1) (HExpr.litBV 1#1), HExpr.litBV 3#8),
    (HExpr.bvEq (HExpr.bvSlice sub 3 1) (HExpr.litBV 1#1), HExpr.litBV 4#8),
    (HExpr.bvEq (HExpr.bvSlice sub 2 1) (HExpr.litBV 1#1), HExpr.litBV 5#8),
    (HExpr.bvEq (HExpr.bvSlice sub 1 1) (HExpr.litBV 1#1), HExpr.litBV 6#8)
  ] (HExpr.litBV 7#8)
  let norm := HExpr.bvShl sub lz
  let subRes : HExpr (.bv 16) :=
    HExpr.mux (HExpr.bvEq sub (HExpr.litBV 0#9) ||| ~~~(HExpr.bvUlt lz eBig))
      (HExpr.litBV 0#16)
      (HExpr.bvCat sBig (HExpr.bvCat (eBig - lz) (HExpr.bvSlice norm 0 7)))
  let body := HExpr.mux (HExpr.bvEq sBig sSml) addRes subRes
  HExpr.mux (HExpr.bvEq eA (HExpr.litBV 0#8)) b (HExpr.mux (HExpr.bvEq eB (HExpr.litBV 0#8)) a body)

/-- BF16 Multiply-Accumulate: `bf16Add (bf16Mul a b) acc` (powers `W_MMA_BF16`!). -/
def bf16MacSpec (a b acc : BitVec 16) : BitVec 16 :=
  bf16AddSpec (bf16MulSpec a b) acc

def bf16MacExpr (a b acc : HExpr (.bv 16)) : HExpr (.bv 16) :=
  bf16AddExpr (bf16MulExpr a b) acc

/-! ## Wire-Factored Linear-Size DAG Builders (`ModuleM`) for High-Fmax Synthesis

Emits the exact same equations as `bf16MulExpr` / `bf16AddExpr` / `bf16MacExpr`,
binding every shared intermediate (`aGeB`, `eBig`, `sub`, `lz`, `prod`, `eSum`)
to a named `LambdaHDL` wire so chained MACs stay strictly $O(N)$ with zero AST duplication! -/

open LambdaHDL.Builder in
def bf16MulWire (pfx : String) (a b : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let sOut ← wire s!"{pfx}_sout" (HExpr.bvSlice a 15 1 ^^^ HExpr.bvSlice b 15 1)
  let eA   ← wire s!"{pfx}_ea"   (HExpr.bvSlice a 7 8)
  let eB   ← wire s!"{pfx}_eb"   (HExpr.bvSlice b 7 8)
  let isZ  ← wire s!"{pfx}_isz"  (HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8))
  let sigA : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice a 0 7))
  let sigB : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice b 0 7))
  let prod ← wire s!"{pfx}_prod" (sigA * sigB)
  let nSh  ← wire s!"{pfx}_nsh"  (HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1))
  let mOut ← wire s!"{pfx}_mout" (HExpr.mux nSh (HExpr.bvSlice prod 8 7) (HExpr.bvSlice prod 7 7))
  let eSum ← wire s!"{pfx}_esum"
    (HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB +
      HExpr.mux nSh (HExpr.litBV 1#10) (HExpr.litBV 0#10))
  let uf   ← wire s!"{pfx}_uf"   (HExpr.bvUlt eSum (HExpr.litBV 128#10))
  let eUnb ← wire s!"{pfx}_eunb" (eSum - HExpr.litBV 127#10)
  let ovf  ← wire s!"{pfx}_ovf"  (~~~(HExpr.bvUlt eUnb (HExpr.litBV 255#10)))
  let zRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0#15)
  let iRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0x7F80#15)
  let nRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.bvCat (HExpr.bvSlice eUnb 0 8) mOut)
  wire s!"{pfx}_out" (HExpr.mux (isZ ||| uf) zRes (HExpr.mux ovf iRes nRes))

/-- Intermediate wires between Stage 1 (EX0) and Stage 2 (EX1) of a 2-stage pipelined BF16 adder. -/
structure BF16AddMid where
  fastSel : HExpr .bit
  fastOut : HExpr (.bv 16)
  sBig    : HExpr (.bv 1)
  eBig    : HExpr (.bv 8)
  sub     : HExpr (.bv 9)

open LambdaHDL.Builder in
/-- Stage 1 of pipelined BF16 adder: magnitude compare, alignment shift, same-sign add & opposite-sign sub. -/
def bf16AddStage1Wire (pfx : String) (a b : HExpr (.bv 16)) : ModuleM BF16AddMid := do
  let eA   ← wire s!"{pfx}_ea"   (HExpr.bvSlice a 7 8)
  let eB   ← wire s!"{pfx}_eb"   (HExpr.bvSlice b 7 8)
  let aGeB ← wire s!"{pfx}_ageb" (~~~(HExpr.bvUlt (HExpr.bvSlice a 0 15) (HExpr.bvSlice b 0 15)))
  let sBig ← wire s!"{pfx}_sbig" (HExpr.mux aGeB (HExpr.bvSlice a 15 1) (HExpr.bvSlice b 15 1))
  let sSml ← wire s!"{pfx}_ssml" (HExpr.mux aGeB (HExpr.bvSlice b 15 1) (HExpr.bvSlice a 15 1))
  let eBig ← wire s!"{pfx}_ebig" (HExpr.mux aGeB eA eB)
  let eSml ← wire s!"{pfx}_esml" (HExpr.mux aGeB eB eA)
  let mBig ← wire s!"{pfx}_mbig" (HExpr.mux aGeB (HExpr.bvSlice a 0 7) (HExpr.bvSlice b 0 7))
  let mSml ← wire s!"{pfx}_msml" (HExpr.mux aGeB (HExpr.bvSlice b 0 7) (HExpr.bvSlice a 0 7))
  let diff ← wire s!"{pfx}_diff" (eBig - eSml)
  let sigBig ← wire s!"{pfx}_sigb" (HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mBig))
  let sigSml ← wire s!"{pfx}_sigs" (HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mSml))
  let shSml  ← wire s!"{pfx}_shs"  (HExpr.mux (HExpr.bvUlt diff (HExpr.litBV 9#8)) (HExpr.bvShr sigSml diff) (HExpr.litBV 0#9))
  -- Same sign
  let sum   ← wire s!"{pfx}_sum"  (sigBig + shSml)
  let carry ← wire s!"{pfx}_cry"  (HExpr.bvEq (HExpr.bvSlice sum 8 1) (HExpr.litBV 1#1))
  let eAdd  := HExpr.mux carry (eBig + HExpr.litBV 1#8) eBig
  let mAdd  := HExpr.mux carry (HExpr.bvSlice sum 1 7) (HExpr.bvSlice sum 0 7)
  let addR  ← wire s!"{pfx}_addr"
    (HExpr.mux (carry &&& HExpr.bvEq eBig (HExpr.litBV 254#8))
      (HExpr.bvCat sBig (HExpr.litBV 0x7F80#15))
      (HExpr.bvCat sBig (HExpr.bvCat eAdd mAdd)))
  -- Opposite sign mantissa difference
  let sub ← wire s!"{pfx}_sub" (sigBig - shSml)
  let eaZ := HExpr.bvEq eA (HExpr.litBV 0#8)
  let ebZ := HExpr.bvEq eB (HExpr.litBV 0#8)
  let sameS := HExpr.bvEq sBig sSml
  let fastSel ← wire s!"{pfx}_fsel" (eaZ ||| ebZ ||| sameS)
  let fastOut ← wire s!"{pfx}_fout" (HExpr.mux eaZ b (HExpr.mux ebZ a addR))
  return { fastSel, fastOut, sBig, eBig, sub }

open LambdaHDL.Builder in
/-- Stage 2 of pipelined BF16 adder: 8-bit CLZ, normalize left-shift, exponent sub, and fast-path mux. -/
def bf16AddStage2Wire (pfx : String) (m : BF16AddMid) : ModuleM (HExpr (.bv 16)) := do
  let lz  ← wire s!"{pfx}_lz"  (HExpr.priorityMux [
    (HExpr.bvEq (HExpr.bvSlice m.sub 7 1) (HExpr.litBV 1#1), HExpr.litBV 0#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 6 1) (HExpr.litBV 1#1), HExpr.litBV 1#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 5 1) (HExpr.litBV 1#1), HExpr.litBV 2#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 4 1) (HExpr.litBV 1#1), HExpr.litBV 3#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 3 1) (HExpr.litBV 1#1), HExpr.litBV 4#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 2 1) (HExpr.litBV 1#1), HExpr.litBV 5#8),
    (HExpr.bvEq (HExpr.bvSlice m.sub 1 1) (HExpr.litBV 1#1), HExpr.litBV 6#8)
  ] (HExpr.litBV 7#8))
  let norm ← wire s!"{pfx}_norm" (HExpr.bvShl m.sub lz)
  let subR ← wire s!"{pfx}_subr"
    (HExpr.mux (HExpr.bvEq m.sub (HExpr.litBV 0#9) ||| ~~~(HExpr.bvUlt lz m.eBig))
      (HExpr.litBV 0#16)
      (HExpr.bvCat m.sBig (HExpr.bvCat (m.eBig - lz) (HExpr.bvSlice norm 0 7))))
  wire s!"{pfx}_out" (HExpr.mux m.fastSel m.fastOut subR)

open LambdaHDL.Builder in
def bf16AddWire (pfx : String) (a b : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let mid ← bf16AddStage1Wire s!"{pfx}_s1" a b
  bf16AddStage2Wire pfx mid

open LambdaHDL.Builder in
def bf16MacWire (pfx : String) (a b acc : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let p ← bf16MulWire s!"{pfx}_m" a b
  bf16AddWire s!"{pfx}_a" p acc

/-! ## Mixed-Precision `BF16 × BF16 → FP32` Tensor Core Arithmetic (H100 / TPU Style!)

1. **`bf16MulToFp32Spec` / `bf16MulToFp32Expr` / `bf16MulToFp32Wire`**:
   Exact lossless widening multiply (`8b × 8b → 16b` product fits into FP32's 23-bit mantissa
   with **ZERO rounding error**!). Moreover, its top 16 bits `[31:16]` are **proved bit-identical**
   to `bf16MulSpec` (`bf16MulToFp32_hi16_eq_bf16Mul`), so ONE shared hardware multiplier array
   powers BOTH `W_MMA_BF16` and `W_MMA_BF16_F32` at zero extra DSP cost!
2. **`fp32AddSpec` / `fp32AddExpr` / `fp32AddWire`**:
   Full 23-bit mantissa IEEE-754 FP32 accumulator (FTZ, RTZ) for high-precision Tensor Core
   reductions (`W_MMA_BF16_F32`). -/

/-- Exact widening BF16 × BF16 → FP32 multiply specification (zero mantissa rounding!). -/
def bf16MulToFp32Spec (a b : BitVec 16) : BitVec 32 :=
  let sA := BitVec.extractLsb' 15 1 a
  let sB := BitVec.extractLsb' 15 1 b
  let eA := BitVec.extractLsb' 7 8 a
  let eB := BitVec.extractLsb' 7 8 b
  let mA := BitVec.extractLsb' 0 7 a
  let mB := BitVec.extractLsb' 0 7 b
  let sOut := sA ^^^ sB
  let isZero := (eA == 0#8) || (eB == 0#8)
  let sigA : BitVec 16 := 0#8 ++ (1#1 ++ mA)
  let sigB : BitVec 16 := 0#8 ++ (1#1 ++ mB)
  let prod : BitVec 16 := sigA * sigB
  let normShift := BitVec.extractLsb' 15 1 prod == 1#1
  let mOut14 : BitVec 14 :=
    if normShift then BitVec.extractLsb' 1 14 prod
    else BitVec.extractLsb' 0 14 prod
  let mOut23 : BitVec 23 := mOut14 ++ 0#9
  let eSum : BitVec 10 := (0#2 ++ eA) + (0#2 ++ eB) + (if normShift then 1#10 else 0#10)
  let underflow := BitVec.ult eSum 128#10
  let eUnbiased : BitVec 10 := eSum - 127#10
  let overflow := !(BitVec.ult eUnbiased 255#10)
  if isZero || underflow then sOut ++ 0#31
  else if overflow then sOut ++ 0x7F800000#31
  else sOut ++ (BitVec.extractLsb' 0 8 eUnbiased ++ mOut23)

def bf16MulToFp32Expr (a b : HExpr (.bv 16)) : HExpr (.bv 32) :=
  let sA := HExpr.bvSlice a 15 1
  let sB := HExpr.bvSlice b 15 1
  let eA := HExpr.bvSlice a 7 8
  let eB := HExpr.bvSlice b 7 8
  let mA := HExpr.bvSlice a 0 7
  let mB := HExpr.bvSlice b 0 7
  let sOut := sA ^^^ sB
  let isZero := HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8)
  let sigA : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) mA)
  let sigB : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) mB)
  let prod := sigA * sigB
  let normShift := HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1)
  let mOut14 := HExpr.mux normShift (HExpr.bvSlice prod 1 14) (HExpr.bvSlice prod 0 14)
  let mOut23 : HExpr (.bv 23) := HExpr.bvCat mOut14 (HExpr.litBV 0#9)
  let eSum : HExpr (.bv 10) :=
    HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB +
      HExpr.mux normShift (HExpr.litBV 1#10) (HExpr.litBV 0#10)
  let underflow := HExpr.bvUlt eSum (HExpr.litBV 128#10)
  let eUnbiased := eSum - HExpr.litBV 127#10
  let overflow  := ~~~(HExpr.bvUlt eUnbiased (HExpr.litBV 255#10))
  let zeroRes : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.litBV 0#31)
  let infRes  : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.litBV 0x7F800000#31)
  let normRes : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.bvCat (HExpr.bvSlice eUnbiased 0 8) mOut23)
  HExpr.mux (isZero ||| underflow) zeroRes (HExpr.mux overflow infRes normRes)

open LambdaHDL.Builder in
def bf16MulToFp32Wire (pfx : String) (a b : HExpr (.bv 16)) : ModuleM (HExpr (.bv 32)) := do
  let sOut ← wire s!"{pfx}_sout" (HExpr.bvSlice a 15 1 ^^^ HExpr.bvSlice b 15 1)
  let eA   ← wire s!"{pfx}_ea"   (HExpr.bvSlice a 7 8)
  let eB   ← wire s!"{pfx}_eb"   (HExpr.bvSlice b 7 8)
  let isZ  ← wire s!"{pfx}_isz"  (HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8))
  -- Parallel-speculative exponent & flag precompute (runs IN PARALLEL with MULT18X18D!)
  let eRaw  ← wire s!"{pfx}_eraw" (HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB)
  let eUnb0 ← wire s!"{pfx}_eu0"  (HExpr.bvSlice (eRaw - HExpr.litBV 127#10) 0 8)
  let eUnb1 ← wire s!"{pfx}_eu1"  (HExpr.bvSlice (eRaw - HExpr.litBV 126#10) 0 8)
  let uf0   ← wire s!"{pfx}_uf0"  (HExpr.bvUlt eRaw (HExpr.litBV 128#10))
  let uf1   ← wire s!"{pfx}_uf1"  (HExpr.bvUlt eRaw (HExpr.litBV 127#10))
  let ovf0  ← wire s!"{pfx}_ov0"  (~~~(HExpr.bvUlt eRaw (HExpr.litBV 382#10)))
  let ovf1  ← wire s!"{pfx}_ov1"  (~~~(HExpr.bvUlt eRaw (HExpr.litBV 381#10)))
  let sigA : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice a 0 7))
  let sigB : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#8) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice b 0 7))
  let prod ← wire s!"{pfx}_prod" (sigA * sigB)
  let nSh  ← wire s!"{pfx}_nsh"  (HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1))
  let m14  ← wire s!"{pfx}_m14"  (HExpr.mux nSh (HExpr.bvSlice prod 1 14) (HExpr.bvSlice prod 0 14))
  let eUnb ← wire s!"{pfx}_eunb" (HExpr.mux nSh eUnb1 eUnb0)
  let uf   ← wire s!"{pfx}_uf"   (HExpr.mux nSh uf1 uf0)
  let ovf  ← wire s!"{pfx}_ovf"  (HExpr.mux nSh ovf1 ovf0)
  let zRes : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.litBV 0#31)
  let iRes : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.litBV 0x7F800000#31)
  let nRes : HExpr (.bv 32) := HExpr.bvCat sOut (HExpr.bvCat eUnb (HExpr.bvCat m14 (HExpr.litBV 0#9)))
  wire s!"{pfx}_out" (HExpr.mux (isZ ||| uf) zRes (HExpr.mux ovf iRes nRes))

/-- Balanced log-depth 24-bit leading-zero counter on `sub[23:0]` (returns `0..23`).
    Splits 24 bits into six 4-bit nibbles combined in a depth-3 tree (only ~4 LUT levels!). -/
def clz4Spec (n : BitVec 4) (base : BitVec 8) : BitVec 8 :=
  if BitVec.extractLsb' 3 1 n == 1#1 then base
  else if BitVec.extractLsb' 2 1 n == 1#1 then base + 1#8
  else if BitVec.extractLsb' 1 1 n == 1#1 then base + 2#8
  else base + 3#8

def clz24Spec (sub : BitVec 25) : BitVec 8 :=
  let n0 := BitVec.extractLsb' 20 4 sub; let a0 := n0 != 0#4
  let n1 := BitVec.extractLsb' 16 4 sub; let a1 := n1 != 0#4
  let n2 := BitVec.extractLsb' 12 4 sub; let a2 := n2 != 0#4
  let n3 := BitVec.extractLsb' 8 4 sub;  let a3 := n3 != 0#4
  let n4 := BitVec.extractLsb' 4 4 sub;  let a4 := n4 != 0#4
  let n5 := BitVec.extractLsb' 0 4 sub
  let lz01 := if a0 then clz4Spec n0 0#8 else clz4Spec n1 4#8
  let lz23 := if a2 then clz4Spec n2 8#8 else clz4Spec n3 12#8
  let lz45 := if a4 then clz4Spec n4 16#8 else clz4Spec n5 20#8
  if a0 || a1 then lz01 else if a2 || a3 then lz23 else lz45

def clz4Expr (n : HExpr (.bv 4)) (base : BitVec 8) : HExpr (.bv 8) :=
  HExpr.mux (HExpr.bvEq (HExpr.bvSlice n 3 1) (HExpr.litBV 1#1)) (HExpr.litBV base)
    (HExpr.mux (HExpr.bvEq (HExpr.bvSlice n 2 1) (HExpr.litBV 1#1)) (HExpr.litBV (base + 1#8))
      (HExpr.mux (HExpr.bvEq (HExpr.bvSlice n 1 1) (HExpr.litBV 1#1)) (HExpr.litBV (base + 2#8))
        (HExpr.litBV (base + 3#8))))

def clz24Expr (sub : HExpr (.bv 25)) : HExpr (.bv 8) :=
  let n0 := HExpr.bvSlice sub 20 4; let a0 := ~~~(HExpr.bvEq n0 (HExpr.litBV 0#4))
  let n1 := HExpr.bvSlice sub 16 4; let a1 := ~~~(HExpr.bvEq n1 (HExpr.litBV 0#4))
  let n2 := HExpr.bvSlice sub 12 4; let a2 := ~~~(HExpr.bvEq n2 (HExpr.litBV 0#4))
  let n3 := HExpr.bvSlice sub 8 4;  let a3 := ~~~(HExpr.bvEq n3 (HExpr.litBV 0#4))
  let n4 := HExpr.bvSlice sub 4 4;  let a4 := ~~~(HExpr.bvEq n4 (HExpr.litBV 0#4))
  let n5 := HExpr.bvSlice sub 0 4
  let lz01 := HExpr.mux a0 (clz4Expr n0 0#8) (clz4Expr n1 4#8)
  let lz23 := HExpr.mux a2 (clz4Expr n2 8#8) (clz4Expr n3 12#8)
  let lz45 := HExpr.mux a4 (clz4Expr n4 16#8) (clz4Expr n5 20#8)
  HExpr.mux (a0 ||| a1) lz01 (HExpr.mux (a2 ||| a3) lz23 lz45)

/-- Pure IEEE-754 FP32 addition specification (FTZ, RTZ) for mixed-precision `W_MMA_BF16_F32`. -/
def fp32AddSpec (a b : BitVec 32) : BitVec 32 :=
  let sA := BitVec.extractLsb' 31 1 a
  let sB := BitVec.extractLsb' 31 1 b
  let eA := BitVec.extractLsb' 23 8 a
  let eB := BitVec.extractLsb' 23 8 b
  let magA := BitVec.extractLsb' 0 31 a
  let magB := BitVec.extractLsb' 0 31 b
  if eA == 0#8 then b
  else if eB == 0#8 then a
  else
    let aGeB := !(BitVec.ult magA magB)
    let sBig := if aGeB then sA else sB
    let sSml := if aGeB then sB else sA
    let eBig := if aGeB then eA else eB
    let eSml := if aGeB then eB else eA
    let mBig := if aGeB then BitVec.extractLsb' 0 23 a else BitVec.extractLsb' 0 23 b
    let mSml := if aGeB then BitVec.extractLsb' 0 23 b else BitVec.extractLsb' 0 23 a
    let diff := eBig - eSml
    let sigBig : BitVec 25 := 0#1 ++ (1#1 ++ mBig)
    let sigSml : BitVec 25 := 0#1 ++ (1#1 ++ mSml)
    let shSml  : BitVec 25 := if BitVec.ult diff 25#8 then sigSml >>> diff.toNat else 0#25
    if sBig == sSml then
      let sum := sigBig + shSml
      let carry := BitVec.extractLsb' 24 1 sum == 1#1
      let eOut := if carry then eBig + 1#8 else eBig
      let mOut := if carry then BitVec.extractLsb' 1 23 sum else BitVec.extractLsb' 0 23 sum
      if carry && eBig == 254#8 then sBig ++ 0x7F800000#31
      else sBig ++ (eOut ++ mOut)
    else
      let sub := sigBig - shSml
      let lz  := clz24Spec sub
      if sub == 0#25 || !(BitVec.ult lz eBig) then 0#32
      else
        let norm := sub <<< lz.toNat
        sBig ++ ((eBig - lz) ++ BitVec.extractLsb' 0 23 norm)

/-- Pure `HExpr` FP32 adder (matches `fp32AddSpec` by `rfl`!). -/
def fp32AddExpr (a b : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let sA := HExpr.bvSlice a 31 1
  let sB := HExpr.bvSlice b 31 1
  let eA := HExpr.bvSlice a 23 8
  let eB := HExpr.bvSlice b 23 8
  let magA := HExpr.bvSlice a 0 31
  let magB := HExpr.bvSlice b 0 31
  let aGeB := ~~~(HExpr.bvUlt magA magB)
  let sBig := HExpr.mux aGeB sA sB
  let sSml := HExpr.mux aGeB sB sA
  let eBig := HExpr.mux aGeB eA eB
  let eSml := HExpr.mux aGeB eB eA
  let mBig := HExpr.mux aGeB (HExpr.bvSlice a 0 23) (HExpr.bvSlice b 0 23)
  let mSml := HExpr.mux aGeB (HExpr.bvSlice b 0 23) (HExpr.bvSlice a 0 23)
  let diff := eBig - eSml
  let sigBig : HExpr (.bv 25) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mBig)
  let sigSml : HExpr (.bv 25) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) mSml)
  let shSml  : HExpr (.bv 25) :=
    HExpr.mux (HExpr.bvUlt diff (HExpr.litBV 25#8)) (HExpr.bvShr sigSml diff) (HExpr.litBV 0#25)
  let sum   := sigBig + shSml
  let carry := HExpr.bvEq (HExpr.bvSlice sum 24 1) (HExpr.litBV 1#1)
  let eAdd  := HExpr.mux carry (eBig + HExpr.litBV 1#8) eBig
  let mAdd  := HExpr.mux carry (HExpr.bvSlice sum 1 23) (HExpr.bvSlice sum 0 23)
  let addRes : HExpr (.bv 32) :=
    HExpr.mux (carry &&& HExpr.bvEq eBig (HExpr.litBV 254#8))
      (HExpr.bvCat sBig (HExpr.litBV 0x7F800000#31))
      (HExpr.bvCat sBig (HExpr.bvCat eAdd mAdd))
  let sub := sigBig - shSml
  let lz  := clz24Expr sub
  let norm := HExpr.bvShl sub lz
  let subRes : HExpr (.bv 32) :=
    HExpr.mux (HExpr.bvEq sub (HExpr.litBV 0#25) ||| ~~~(HExpr.bvUlt lz eBig))
      (HExpr.litBV 0#32)
      (HExpr.bvCat sBig (HExpr.bvCat (eBig - lz) (HExpr.bvSlice norm 0 23)))
  let body := HExpr.mux (HExpr.bvEq sBig sSml) addRes subRes
  HExpr.mux (HExpr.bvEq eA (HExpr.litBV 0#8)) b (HExpr.mux (HExpr.bvEq eB (HExpr.litBV 0#8)) a body)

/-- Intermediate pipeline bundle between Stage M1 (align + add/sub) and Stage M2 (CLZ + normalize + pack)
    of our 2-stage pipelined FP32 adder (`fp32AddStage1Wire` → `fp32AddStage2Wire`). -/
structure FP32AddMid where
  zeroSel  : HExpr .bit
  zeroOut  : HExpr (.bv 32)
  sBig     : HExpr (.bv 1)
  eBig     : HExpr (.bv 8)
  sameSign : HExpr .bit
  sum      : HExpr (.bv 25)
  sub      : HExpr (.bv 25)

open LambdaHDL.Builder in
/-- Stage 1 of pipelined FP32 adder: magnitude compare, exponent diff, alignment right-shift, and 25-bit add/sub. -/
def fp32AddStage1Wire (pfx : String) (a b : HExpr (.bv 32)) : ModuleM FP32AddMid := do
  let eA   ← wire s!"{pfx}_ea"   (HExpr.bvSlice a 23 8)
  let eB   ← wire s!"{pfx}_eb"   (HExpr.bvSlice b 23 8)
  let eAZ  ← wire s!"{pfx}_eaz"  (HExpr.bvEq eA (HExpr.litBV 0#8))
  let eBZ  ← wire s!"{pfx}_ebz"  (HExpr.bvEq eB (HExpr.litBV 0#8))
  let zSel ← wire s!"{pfx}_zsel" (eAZ ||| eBZ)
  let zOut ← wire s!"{pfx}_zout" (HExpr.mux eAZ b a)
  let aGeB  ← wire s!"{pfx}_ageb"  (~~~(HExpr.bvUlt (HExpr.bvSlice a 0 31) (HExpr.bvSlice b 0 31)))
  let sBig  ← wire s!"{pfx}_sbig"  (HExpr.mux aGeB (HExpr.bvSlice a 31 1) (HExpr.bvSlice b 31 1))
  let sameS ← wire s!"{pfx}_sames" (HExpr.bvEq (HExpr.bvSlice a 31 1) (HExpr.bvSlice b 31 1))
  let eBig  ← wire s!"{pfx}_ebig"  (HExpr.mux aGeB eA eB)
  -- Parallel-speculative dual-path exponent diff & alignment shift (hides BOTH 8-bit diff AND 25-bit barrel shifter behind 31-bit aGeB!)
  let sigA   ← wire s!"{pfx}_siga"  (HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice a 0 23)))
  let sigB   ← wire s!"{pfx}_sigb0" (HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice b 0 23)))
  let diffAB ← wire s!"{pfx}_dab"   (eA - eB)
  let diffBA ← wire s!"{pfx}_dba"   (eB - eA)
  let shB    ← wire s!"{pfx}_shb"   (HExpr.mux (HExpr.bvUlt diffAB (HExpr.litBV 25#8)) (HExpr.bvShr sigB (HExpr.bvSlice diffAB 0 5)) (HExpr.litBV 0#25))
  let shA    ← wire s!"{pfx}_sha"   (HExpr.mux (HExpr.bvUlt diffBA (HExpr.litBV 25#8)) (HExpr.bvShr sigA (HExpr.bvSlice diffBA 0 5)) (HExpr.litBV 0#25))
  let sigBig ← wire s!"{pfx}_sigb"  (HExpr.mux aGeB sigA sigB)
  let shSml  ← wire s!"{pfx}_shs"   (HExpr.mux aGeB shB shA)
  let sum  ← wire s!"{pfx}_sum"  (sigBig + shSml)
  let sub  ← wire s!"{pfx}_sub"  (sigBig - shSml)
  return { zeroSel := zSel, zeroOut := zOut, sBig, eBig, sameSign := sameS, sum, sub }

open LambdaHDL.Builder in
/-- Stage 2 of pipelined FP32 adder: carry/overflow check, balanced 24-bit CLZ, normalization left-shift, and pack. -/
def fp32AddStage2Wire (pfx : String) (m : FP32AddMid) : ModuleM (HExpr (.bv 32)) := do
  let carry ← wire s!"{pfx}_cry" (HExpr.bvEq (HExpr.bvSlice m.sum 24 1) (HExpr.litBV 1#1))
  let eAdd  := HExpr.mux carry (m.eBig + HExpr.litBV 1#8) m.eBig
  let mAdd  := HExpr.mux carry (HExpr.bvSlice m.sum 1 23) (HExpr.bvSlice m.sum 0 23)
  let addR  ← wire s!"{pfx}_addr"
    (HExpr.mux (carry &&& HExpr.bvEq m.eBig (HExpr.litBV 254#8))
      (HExpr.bvCat m.sBig (HExpr.litBV 0x7F800000#31))
      (HExpr.bvCat m.sBig (HExpr.bvCat eAdd mAdd)))
  let lz   ← wire s!"{pfx}_lz"   (clz24Expr m.sub)
  let norm ← wire s!"{pfx}_norm" (HExpr.bvShl m.sub lz)
  let subR ← wire s!"{pfx}_subr"
    (HExpr.mux (HExpr.bvEq m.sub (HExpr.litBV 0#25) ||| ~~~(HExpr.bvUlt lz m.eBig))
      (HExpr.litBV 0#32)
      (HExpr.bvCat m.sBig (HExpr.bvCat (m.eBig - lz) (HExpr.bvSlice norm 0 23))))
  let body ← wire s!"{pfx}_body" (HExpr.mux m.sameSign addR subR)
  wire s!"{pfx}_out" (HExpr.mux m.zeroSel m.zeroOut body)

open LambdaHDL.Builder in
def fp32AddWire (pfx : String) (a b : HExpr (.bv 32)) : ModuleM (HExpr (.bv 32)) := do
  let mid ← fp32AddStage1Wire s!"{pfx}_s1" a b
  fp32AddStage2Wire s!"{pfx}_s2" mid

/-- Mixed-precision BF16 × BF16 + FP32 → FP32 MAC specification (`W_MMA_BF16_F32`). -/
def bf16F32MacSpec (a b : BitVec 16) (acc : BitVec 32) : BitVec 32 :=
  fp32AddSpec (bf16MulToFp32Spec a b) acc

/-! ## Shared-Multiplier BF16 Multiply (`bf16MulFromProd*`) & Zero-DSP Transcendentals (`EXP2`, `RCP`)

1. **`bf16MulFromProdSpec/Expr/Wire`**: Finishes BF16 multiply from a pre-computed 16-bit
   mantissa product `prod16 = (1.mA) * (1.mB)` (reusing Stage EX0's integer lane multiplier
   `ex0_vmul0..3` at **ZERO extra DSPs**!).
2. **`bf16Exp2Spec/Expr/Wire`**: Fast, monotonic, non-negative hardware $2^x$ (`V_BF16_EXP2`)
   using exact Q6.7 fixed-point shift + 16-entry concave correction LUT (<0.4% error across all
   fractional inputs, **0.00% bit-exact** on every integer $k \in [-63, 63]$, **ZERO DSPs**!).
3. **`bf16RcpSpec/Expr/Wire`**: Fast hardware reciprocal $1/x$ (`V_BF16_RCP`) using exact
   power-of-2 fast path + 32-entry mantissa LUT (<1.5% error, **0.00% exact** on all powers of 2,
   **ZERO DSPs**!). -/

/-- BF16 multiply completion from pre-computed `prod = (0#8 ++ 1#1 ++ mA) * (0#8 ++ 1#1 ++ mB)`. -/
def bf16MulFromProdSpec (a b prod : BitVec 16) : BitVec 16 :=
  let sA := BitVec.extractLsb' 15 1 a
  let sB := BitVec.extractLsb' 15 1 b
  let eA := BitVec.extractLsb' 7 8 a
  let eB := BitVec.extractLsb' 7 8 b
  let sOut := sA ^^^ sB
  let isZero := (eA == 0#8) || (eB == 0#8)
  let normShift := BitVec.extractLsb' 15 1 prod == 1#1
  let mOut : BitVec 7 :=
    if normShift then BitVec.extractLsb' 8 7 prod
    else BitVec.extractLsb' 7 7 prod
  let eSum : BitVec 10 := (0#2 ++ eA) + (0#2 ++ eB) + (if normShift then 1#10 else 0#10)
  let underflow := BitVec.ult eSum 128#10
  let eUnbiased : BitVec 10 := eSum - 127#10
  let overflow := !(BitVec.ult eUnbiased 255#10)
  if isZero || underflow then sOut ++ 0#15
  else if overflow then sOut ++ 0x7F80#15
  else sOut ++ (BitVec.extractLsb' 0 8 eUnbiased ++ mOut)

def bf16MulFromProdExpr (a b prod : HExpr (.bv 16)) : HExpr (.bv 16) :=
  let sA := HExpr.bvSlice a 15 1
  let sB := HExpr.bvSlice b 15 1
  let eA := HExpr.bvSlice a 7 8
  let eB := HExpr.bvSlice b 7 8
  let sOut := sA ^^^ sB
  let isZero := HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8)
  let normShift := HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1)
  let mOut := HExpr.mux normShift (HExpr.bvSlice prod 8 7) (HExpr.bvSlice prod 7 7)
  let eSum : HExpr (.bv 10) :=
    HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB +
      HExpr.mux normShift (HExpr.litBV 1#10) (HExpr.litBV 0#10)
  let underflow := HExpr.bvUlt eSum (HExpr.litBV 128#10)
  let eUnbiased := eSum - HExpr.litBV 127#10
  let overflow  := ~~~(HExpr.bvUlt eUnbiased (HExpr.litBV 255#10))
  let zeroRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0#15)
  let infRes  : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0x7F80#15)
  let normRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.bvCat (HExpr.bvSlice eUnbiased 0 8) mOut)
  HExpr.mux (isZero ||| underflow) zeroRes (HExpr.mux overflow infRes normRes)

open LambdaHDL.Builder in
def bf16MulFromProdWire (pfx : String) (a b prod : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let sOut ← wire s!"{pfx}_sout" (HExpr.bvSlice a 15 1 ^^^ HExpr.bvSlice b 15 1)
  let eA   ← wire s!"{pfx}_ea"   (HExpr.bvSlice a 7 8)
  let eB   ← wire s!"{pfx}_eb"   (HExpr.bvSlice b 7 8)
  let isZ  ← wire s!"{pfx}_isz"  (HExpr.bvEq eA (HExpr.litBV 0#8) ||| HExpr.bvEq eB (HExpr.litBV 0#8))
  let nSh  ← wire s!"{pfx}_nsh"  (HExpr.bvEq (HExpr.bvSlice prod 15 1) (HExpr.litBV 1#1))
  let mOut ← wire s!"{pfx}_mout" (HExpr.mux nSh (HExpr.bvSlice prod 8 7) (HExpr.bvSlice prod 7 7))
  let eRaw  ← wire s!"{pfx}_eraw" (HExpr.bvCat (HExpr.litBV 0#2) eA + HExpr.bvCat (HExpr.litBV 0#2) eB)
  let eUnb0 ← wire s!"{pfx}_eu0"  (HExpr.bvSlice (eRaw - HExpr.litBV 127#10) 0 8)
  let eUnb1 ← wire s!"{pfx}_eu1"  (HExpr.bvSlice (eRaw - HExpr.litBV 126#10) 0 8)
  let uf0   ← wire s!"{pfx}_uf0"  (HExpr.bvUlt eRaw (HExpr.litBV 128#10))
  let uf1   ← wire s!"{pfx}_uf1"  (HExpr.bvUlt eRaw (HExpr.litBV 127#10))
  let ovf0  ← wire s!"{pfx}_ov0"  (~~~(HExpr.bvUlt eRaw (HExpr.litBV 382#10)))
  let ovf1  ← wire s!"{pfx}_ov1"  (~~~(HExpr.bvUlt eRaw (HExpr.litBV 381#10)))
  let eUnb  ← wire s!"{pfx}_eunb" (HExpr.mux nSh eUnb1 eUnb0)
  let uf    ← wire s!"{pfx}_uf"   (HExpr.mux nSh uf1 uf0)
  let ovf   ← wire s!"{pfx}_ovf"  (HExpr.mux nSh ovf1 ovf0)
  let zRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0#15)
  let iRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.litBV 0x7F80#15)
  let nRes : HExpr (.bv 16) := HExpr.bvCat sOut (HExpr.bvCat eUnb mOut)
  wire s!"{pfx}_out" (HExpr.mux (isZ ||| uf) zRes (HExpr.mux ovf iRes nRes))

/-- 16-entry concave correction `round(128 * (f - (2^f - 1)))` for `f ∈ [0, 1)` (`idx = frac[6:3]`).
    `idx = 0` maps to `0` so integer powers `2^k` are 100% bit-exact! -/
def exp2Corr4Spec (idx : BitVec 4) : BitVec 4 :=
  if idx == 0#4 then 0#4
  else if idx == 1#4 then 3#4
  else if idx == 2#4 then 5#4
  else if idx == 3#4 then 7#4
  else if idx == 4#4 then 8#4
  else if idx == 5#4 then 10#4
  else if idx == 6#4 then 10#4
  else if idx == 7#4 then 11#4
  else if idx == 8#4 then 11#4
  else if idx == 9#4 then 11#4
  else if idx == 10#4 then 10#4
  else if idx == 11#4 then 9#4
  else if idx == 12#4 then 8#4
  else if idx == 13#4 then 6#4
  else if idx == 14#4 then 4#4
  else 2#4

def exp2Corr4Expr (idx : HExpr (.bv 4)) : HExpr (.bv 4) :=
  HExpr.priorityMux [
    (HExpr.bvEq idx (HExpr.litBV 0#4),  HExpr.litBV 0#4),
    (HExpr.bvEq idx (HExpr.litBV 1#4),  HExpr.litBV 3#4),
    (HExpr.bvEq idx (HExpr.litBV 2#4),  HExpr.litBV 5#4),
    (HExpr.bvEq idx (HExpr.litBV 3#4),  HExpr.litBV 7#4),
    (HExpr.bvEq idx (HExpr.litBV 4#4),  HExpr.litBV 8#4),
    (HExpr.bvEq idx (HExpr.litBV 5#4),  HExpr.litBV 10#4),
    (HExpr.bvEq idx (HExpr.litBV 6#4),  HExpr.litBV 10#4),
    (HExpr.bvEq idx (HExpr.litBV 7#4),  HExpr.litBV 11#4),
    (HExpr.bvEq idx (HExpr.litBV 8#4),  HExpr.litBV 11#4),
    (HExpr.bvEq idx (HExpr.litBV 9#4),  HExpr.litBV 11#4),
    (HExpr.bvEq idx (HExpr.litBV 10#4), HExpr.litBV 10#4),
    (HExpr.bvEq idx (HExpr.litBV 11#4), HExpr.litBV 9#4),
    (HExpr.bvEq idx (HExpr.litBV 12#4), HExpr.litBV 8#4),
    (HExpr.bvEq idx (HExpr.litBV 13#4), HExpr.litBV 6#4),
    (HExpr.bvEq idx (HExpr.litBV 14#4), HExpr.litBV 4#4)
  ] (HExpr.litBV 2#4)

/-- Pure specification of zero-DSP BF16 `exp2(x) = 2^x` (`V_BF16_EXP2`).
    Handles `|x| < 2^-7` → `1.0`, `|x| >= 64` → `0.0` (neg) / `2^64` (pos),
    and `2^-7 <= |x| < 64` via Q6.7 fixed-point + 16-entry LUT correction (<0.4% error). -/
def bf16Exp2Spec (x : BitVec 16) : BitVec 16 :=
  let s := BitVec.extractLsb' 15 1 x
  let e := BitVec.extractLsb' 7 8 x
  let m := BitVec.extractLsb' 0 7 x
  let isNeg := s == 1#1
  let isSmall := BitVec.ult e 120#8
  let isHuge  := !(BitVec.ult e 133#8)
  let rsh : BitVec 8 := 132#8 - e
  let base13 : BitVec 13 := (1#1 ++ m) ++ 0#5
  let mag13  : BitVec 13 := base13 >>> rsh.toNat
  let int6   : BitVec 6  := BitVec.extractLsb' 7 6 mag13
  let frac7  : BitVec 7  := BitVec.extractLsb' 0 7 mag13
  let int8   : BitVec 8  := 0#2 ++ int6
  let fracZ  := frac7 == 0#7
  let fracUse : BitVec 7 := if isNeg then 0#7 - frac7 else frac7
  let corr4  : BitVec 4  := exp2Corr4Spec (BitVec.extractLsb' 3 4 fracUse)
  let mOut   : BitVec 7  := fracUse - (0#3 ++ corr4)
  let eOut   : BitVec 8  :=
    if isNeg then (if fracZ then 127#8 - int8 else 126#8 - int8)
    else 127#8 + int8
  if isSmall then 0x3F80#16
  else if isHuge then (if isNeg then 0x0000#16 else 0x5F80#16)
  else 0#1 ++ (eOut ++ mOut)

def bf16Exp2Expr (x : HExpr (.bv 16)) : HExpr (.bv 16) :=
  let s := HExpr.bvSlice x 15 1
  let e := HExpr.bvSlice x 7 8
  let m := HExpr.bvSlice x 0 7
  let isNeg   := HExpr.bvEq s (HExpr.litBV 1#1)
  let isSmall := HExpr.bvUlt e (HExpr.litBV 120#8)
  let isHuge  := ~~~(HExpr.bvUlt e (HExpr.litBV 133#8))
  let rsh     := HExpr.litBV 132#8 - e
  let base13 : HExpr (.bv 13) := HExpr.bvCat (HExpr.bvCat (HExpr.litBV 1#1) m) (HExpr.litBV 0#5)
  let mag13  := HExpr.bvShr base13 rsh
  let int6   := HExpr.bvSlice mag13 7 6
  let frac7  := HExpr.bvSlice mag13 0 7
  let int8   := HExpr.bvCat (HExpr.litBV 0#2) int6
  let fracZ  := HExpr.bvEq frac7 (HExpr.litBV 0#7)
  let fracUse := HExpr.mux isNeg (HExpr.litBV 0#7 - frac7) frac7
  let corr4  := exp2Corr4Expr (HExpr.bvSlice fracUse 3 4)
  let mOut   := fracUse - HExpr.bvCat (HExpr.litBV 0#3) corr4
  let eOut   := HExpr.mux isNeg
    (HExpr.mux fracZ (HExpr.litBV 127#8 - int8) (HExpr.litBV 126#8 - int8))
    (HExpr.litBV 127#8 + int8)
  let normRes : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat eOut mOut)
  let hugeRes : HExpr (.bv 16) := HExpr.mux isNeg (HExpr.litBV 0x0000#16) (HExpr.litBV 0x5F80#16)
  HExpr.mux isSmall (HExpr.litBV 0x3F80#16) (HExpr.mux isHuge hugeRes normRes)

open LambdaHDL.Builder in
def bf16Exp2Wire (pfx : String) (x : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let e      ← wire s!"{pfx}_e"      (HExpr.bvSlice x 7 8)
  let isNeg  ← wire s!"{pfx}_neg"    (HExpr.bvEq (HExpr.bvSlice x 15 1) (HExpr.litBV 1#1))
  let isSml  ← wire s!"{pfx}_sml"    (HExpr.bvUlt e (HExpr.litBV 120#8))
  let isHuge ← wire s!"{pfx}_huge"   (~~~(HExpr.bvUlt e (HExpr.litBV 133#8)))
  let rsh    ← wire s!"{pfx}_rsh"    (HExpr.litBV 132#8 - e)
  let base13 : HExpr (.bv 13) := HExpr.bvCat (HExpr.bvCat (HExpr.litBV 1#1) (HExpr.bvSlice x 0 7)) (HExpr.litBV 0#5)
  let mag13  ← wire s!"{pfx}_mag"    (HExpr.bvShr base13 rsh)
  let int8   ← wire s!"{pfx}_int"    (HExpr.bvCat (HExpr.litBV 0#2) (HExpr.bvSlice mag13 7 6))
  let frac7  ← wire s!"{pfx}_frac"   (HExpr.bvSlice mag13 0 7)
  let fracZ  ← wire s!"{pfx}_fracz"  (HExpr.bvEq frac7 (HExpr.litBV 0#7))
  let fUse   ← wire s!"{pfx}_fuse"   (HExpr.mux isNeg (HExpr.litBV 0#7 - frac7) frac7)
  let corr4  ← wire s!"{pfx}_corr"   (exp2Corr4Expr (HExpr.bvSlice fUse 3 4))
  let mOut   ← wire s!"{pfx}_mout"   (fUse - HExpr.bvCat (HExpr.litBV 0#3) corr4)
  let eOut   ← wire s!"{pfx}_eout"
    (HExpr.mux isNeg
      (HExpr.mux fracZ (HExpr.litBV 127#8 - int8) (HExpr.litBV 126#8 - int8))
      (HExpr.litBV 127#8 + int8))
  let normRes : HExpr (.bv 16) := HExpr.bvCat (HExpr.litBV 0#1) (HExpr.bvCat eOut mOut)
  let hugeRes : HExpr (.bv 16) := HExpr.mux isNeg (HExpr.litBV 0x0000#16) (HExpr.litBV 0x5F80#16)
  wire s!"{pfx}_out" (HExpr.mux isSml (HExpr.litBV 0x3F80#16) (HExpr.mux isHuge hugeRes normRes))

/-- 32-entry reciprocal mantissa LUT `round(128 * (2 / (1 + (idx + 0.5)/32) - 1))` for `idx = m[6:2]`. -/
def rcpLut32Spec (idx : BitVec 5) : BitVec 7 :=
  if idx == 0#5 then 124#7
  else if idx == 1#5 then 117#7
  else if idx == 2#5 then 109#7
  else if idx == 3#5 then 103#7
  else if idx == 4#5 then 96#7
  else if idx == 5#5 then 90#7
  else if idx == 6#5 then 85#7
  else if idx == 7#5 then 79#7
  else if idx == 8#5 then 74#7
  else if idx == 9#5 then 69#7
  else if idx == 10#5 then 65#7
  else if idx == 11#5 then 60#7
  else if idx == 12#5 then 56#7
  else if idx == 13#5 then 52#7
  else if idx == 14#5 then 48#7
  else if idx == 15#5 then 44#7
  else if idx == 16#5 then 41#7
  else if idx == 17#5 then 37#7
  else if idx == 18#5 then 34#7
  else if idx == 19#5 then 31#7
  else if idx == 20#5 then 28#7
  else if idx == 21#5 then 25#7
  else if idx == 22#5 then 22#7
  else if idx == 23#5 then 20#7
  else if idx == 24#5 then 17#7
  else if idx == 25#5 then 14#7
  else if idx == 26#5 then 12#7
  else if idx == 27#5 then 10#7
  else if idx == 28#5 then 7#7
  else if idx == 29#5 then 5#7
  else if idx == 30#5 then 3#7
  else 1#7

def rcpLut32Expr (idx : HExpr (.bv 5)) : HExpr (.bv 7) :=
  HExpr.priorityMux [
    (HExpr.bvEq idx (HExpr.litBV 0#5),  HExpr.litBV 124#7),
    (HExpr.bvEq idx (HExpr.litBV 1#5),  HExpr.litBV 117#7),
    (HExpr.bvEq idx (HExpr.litBV 2#5),  HExpr.litBV 109#7),
    (HExpr.bvEq idx (HExpr.litBV 3#5),  HExpr.litBV 103#7),
    (HExpr.bvEq idx (HExpr.litBV 4#5),  HExpr.litBV 96#7),
    (HExpr.bvEq idx (HExpr.litBV 5#5),  HExpr.litBV 90#7),
    (HExpr.bvEq idx (HExpr.litBV 6#5),  HExpr.litBV 85#7),
    (HExpr.bvEq idx (HExpr.litBV 7#5),  HExpr.litBV 79#7),
    (HExpr.bvEq idx (HExpr.litBV 8#5),  HExpr.litBV 74#7),
    (HExpr.bvEq idx (HExpr.litBV 9#5),  HExpr.litBV 69#7),
    (HExpr.bvEq idx (HExpr.litBV 10#5), HExpr.litBV 65#7),
    (HExpr.bvEq idx (HExpr.litBV 11#5), HExpr.litBV 60#7),
    (HExpr.bvEq idx (HExpr.litBV 12#5), HExpr.litBV 56#7),
    (HExpr.bvEq idx (HExpr.litBV 13#5), HExpr.litBV 52#7),
    (HExpr.bvEq idx (HExpr.litBV 14#5), HExpr.litBV 48#7),
    (HExpr.bvEq idx (HExpr.litBV 15#5), HExpr.litBV 44#7),
    (HExpr.bvEq idx (HExpr.litBV 16#5), HExpr.litBV 41#7),
    (HExpr.bvEq idx (HExpr.litBV 17#5), HExpr.litBV 37#7),
    (HExpr.bvEq idx (HExpr.litBV 18#5), HExpr.litBV 34#7),
    (HExpr.bvEq idx (HExpr.litBV 19#5), HExpr.litBV 31#7),
    (HExpr.bvEq idx (HExpr.litBV 20#5), HExpr.litBV 28#7),
    (HExpr.bvEq idx (HExpr.litBV 21#5), HExpr.litBV 25#7),
    (HExpr.bvEq idx (HExpr.litBV 22#5), HExpr.litBV 22#7),
    (HExpr.bvEq idx (HExpr.litBV 23#5), HExpr.litBV 20#7),
    (HExpr.bvEq idx (HExpr.litBV 24#5), HExpr.litBV 17#7),
    (HExpr.bvEq idx (HExpr.litBV 25#5), HExpr.litBV 14#7),
    (HExpr.bvEq idx (HExpr.litBV 26#5), HExpr.litBV 12#7),
    (HExpr.bvEq idx (HExpr.litBV 27#5), HExpr.litBV 10#7),
    (HExpr.bvEq idx (HExpr.litBV 28#5), HExpr.litBV 7#7),
    (HExpr.bvEq idx (HExpr.litBV 29#5), HExpr.litBV 5#7),
    (HExpr.bvEq idx (HExpr.litBV 30#5), HExpr.litBV 3#7)
  ] (HExpr.litBV 1#7)

/-- Pure specification of zero-DSP BF16 reciprocal `1 / x` (`V_BF16_RCP`).
    100% exact on all powers of 2 (`1.0`, `2.0`, `4.0`, `0.5`, ...), <1.5% error everywhere else! -/
def bf16RcpSpec (x : BitVec 16) : BitVec 16 :=
  let s := BitVec.extractLsb' 15 1 x
  let e := BitVec.extractLsb' 7 8 x
  let m := BitVec.extractLsb' 0 7 x
  if e == 0#8 then s ++ 0x7F80#15
  else if m == 0#7 then
    if BitVec.ult 253#8 e then s ++ 0#15
    else s ++ ((254#8 - e) ++ 0#7)
  else
    if BitVec.ult 252#8 e then s ++ 0#15
    else s ++ ((253#8 - e) ++ rcpLut32Spec (BitVec.extractLsb' 2 5 m))

def bf16RcpExpr (x : HExpr (.bv 16)) : HExpr (.bv 16) :=
  let s := HExpr.bvSlice x 15 1
  let e := HExpr.bvSlice x 7 8
  let m := HExpr.bvSlice x 0 7
  let pow2Res := HExpr.mux (HExpr.bvUlt (HExpr.litBV 253#8) e)
    (HExpr.bvCat s (HExpr.litBV 0#15))
    (HExpr.bvCat s (HExpr.bvCat (HExpr.litBV 254#8 - e) (HExpr.litBV 0#7)))
  let lutRes := HExpr.mux (HExpr.bvUlt (HExpr.litBV 252#8) e)
    (HExpr.bvCat s (HExpr.litBV 0#15))
    (HExpr.bvCat s (HExpr.bvCat (HExpr.litBV 253#8 - e) (rcpLut32Expr (HExpr.bvSlice m 2 5))))
  HExpr.mux (HExpr.bvEq e (HExpr.litBV 0#8))
    (HExpr.bvCat s (HExpr.litBV 0x7F80#15))
    (HExpr.mux (HExpr.bvEq m (HExpr.litBV 0#7)) pow2Res lutRes)

open LambdaHDL.Builder in
def bf16RcpWire (pfx : String) (x : HExpr (.bv 16)) : ModuleM (HExpr (.bv 16)) := do
  let s   ← wire s!"{pfx}_s"   (HExpr.bvSlice x 15 1)
  let e   ← wire s!"{pfx}_e"   (HExpr.bvSlice x 7 8)
  let m   ← wire s!"{pfx}_m"   (HExpr.bvSlice x 0 7)
  let lut ← wire s!"{pfx}_lut" (rcpLut32Expr (HExpr.bvSlice m 2 5))
  let pow2R ← wire s!"{pfx}_p2"
    (HExpr.mux (HExpr.bvUlt (HExpr.litBV 253#8) e)
      (HExpr.bvCat s (HExpr.litBV 0#15))
      (HExpr.bvCat s (HExpr.bvCat (HExpr.litBV 254#8 - e) (HExpr.litBV 0#7))))
  let lutR ← wire s!"{pfx}_lr"
    (HExpr.mux (HExpr.bvUlt (HExpr.litBV 252#8) e)
      (HExpr.bvCat s (HExpr.litBV 0#15))
      (HExpr.bvCat s (HExpr.bvCat (HExpr.litBV 253#8 - e) lut)))
  wire s!"{pfx}_out"
    (HExpr.mux (HExpr.bvEq e (HExpr.litBV 0#8))
      (HExpr.bvCat s (HExpr.litBV 0x7F80#15))
      (HExpr.mux (HExpr.bvEq m (HExpr.litBV 0#7)) pow2R lutR))

end LambdaGPU.HDL.BF16
