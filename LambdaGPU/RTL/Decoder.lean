import Sparkle
import LambdaGPU.Spec.ISA

/-!
# Synthesizable λISA-64 Instruction Field Extractor (`LambdaGPU.RTL.Decoder`)

Extracts all 9 orthogonal fields from a 64-bit λISA-64 instruction word
using pure combinational wire slices (zero gates in Verilog).
-/

namespace LambdaGPU.RTL

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open LambdaGPU.ISA

@[inline] def decWaitMask {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 4) :=
  inst.map (BitVec.extractLsb' 60 4 ·)

@[inline] def decDepBar {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 2) :=
  inst.map (BitVec.extractLsb' 58 2 ·)

@[inline] def decPred {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 3) :=
  inst.map (BitVec.extractLsb' 55 3 ·)

@[inline] def decOpcode {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 8) :=
  inst.map (BitVec.extractLsb' 47 8 ·)

@[inline] def decDst {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 7) :=
  inst.map (BitVec.extractLsb' 40 7 ·)

@[inline] def decSrc0 {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 8) :=
  inst.map (BitVec.extractLsb' 32 8 ·)

@[inline] def decSrc1 {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 8) :=
  inst.map (BitVec.extractLsb' 24 8 ·)

@[inline] def decSrc2 {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 8) :=
  inst.map (BitVec.extractLsb' 16 8 ·)

@[inline] def decImm16 {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 16) :=
  inst.map (BitVec.extractLsb' 0 16 ·)

@[inline] def decImm32 {dom : DomainConfig} (inst : Signal dom (BitVec 64)) : Signal dom (BitVec 32) :=
  inst.map (BitVec.extractLsb' 0 32 ·)

end LambdaGPU.RTL
