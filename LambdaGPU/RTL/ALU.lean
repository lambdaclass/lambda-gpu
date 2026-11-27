import Sparkle
import LambdaGPU.Spec.ISA

/-!
# Synthesizable λ-GPU Scalar & Vector Lane ALUs (`LambdaGPU.RTL.ALU`)

Written purely in Sparkle Signal-native operators so every block:
1. Synthesizes cleanly to SystemVerilog (`#writeVerilogDesign`)
2. Runs in Sparkle's C++ JIT simulator
3. Admits machine-checked bit-exact equivalence proofs against `Spec/ISA.lean`
-/

namespace LambdaGPU.RTL

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open LambdaGPU.ISA

/-- Synthesizable sign-extension from 8-bit to 32-bit using pure Signal ops. -/
@[inline] def sext8to32 {dom : DomainConfig}
    (x : Signal dom (BitVec 8)) : Signal dom (BitVec 32) :=
  let signBit := x.map (BitVec.extractLsb' 7 1 ·)
  let hi := Signal.mux (signBit === (1#1 : BitVec 1))
    (Signal.lit dom 0xFFFFFF#24)
    (Signal.lit dom 0#24)
  hi ++ x

/-- Synthesizable sign-extension from 16-bit to 32-bit using pure Signal ops. -/
@[inline] def sext16to32 {dom : DomainConfig}
    (x : Signal dom (BitVec 16)) : Signal dom (BitVec 32) :=
  let signBit := x.map (BitVec.extractLsb' 15 1 ·)
  let hi := Signal.mux (signBit === (1#1 : BitVec 1))
    (Signal.lit dom 0xFFFF#16)
    (Signal.lit dom 0#16)
  hi ++ x

/-- Synthesizable packed 4×INT8 signed dot-product accumulate (`V_DP4A`). -/
@[inline] def dp4aSig {dom : DomainConfig}
    (a b acc : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let a0 := sext8to32 (a.map (BitVec.extractLsb' 0 8 ·))
  let a1 := sext8to32 (a.map (BitVec.extractLsb' 8 8 ·))
  let a2 := sext8to32 (a.map (BitVec.extractLsb' 16 8 ·))
  let a3 := sext8to32 (a.map (BitVec.extractLsb' 24 8 ·))
  let b0 := sext8to32 (b.map (BitVec.extractLsb' 0 8 ·))
  let b1 := sext8to32 (b.map (BitVec.extractLsb' 8 8 ·))
  let b2 := sext8to32 (b.map (BitVec.extractLsb' 16 8 ·))
  let b3 := sext8to32 (b.map (BitVec.extractLsb' 24 8 ·))
  acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3

/-- Synthesizable 32-bit Vector Lane ALU (`Op.V_ADD .. Op.V_SEL`). -/
def valuSig {dom : DomainConfig}
    (opcode : Signal dom (BitVec 8))
    (a b c : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let shamt32 : Signal dom (BitVec 32) := (0#27 : BitVec 27) ++ (b.map (BitVec.extractLsb' 0 5 ·))
  let isSlt   := Signal.slt a b
  let cNonZero := Signal.mux (c === (0#32 : BitVec 32)) (Signal.lit dom false) (Signal.lit dom true)
  hw_cond (Signal.lit dom 0#32)
    | (opcode === Op.V_ADD)  => a + b
    | (opcode === Op.V_SUB)  => a - b
    | (opcode === Op.V_MUL)  => a * b
    | (opcode === Op.V_MAC)  => a * b + c
    | (opcode === Op.V_DP4A) => dp4aSig a b c
    | (opcode === Op.V_AND)  => a &&& b
    | (opcode === Op.V_OR)   => a ||| b
    | (opcode === Op.V_XOR)  => a ^^^ b
    | (opcode === Op.V_SHL)  => a <<< shamt32
    | (opcode === Op.V_SHR)  => a >>> shamt32
    | (opcode === Op.V_SRA)  => Signal.ashr a shamt32
    | (opcode === Op.V_MIN)  => Signal.mux isSlt a b
    | (opcode === Op.V_MAX)  => Signal.mux isSlt b a
    | (opcode === Op.V_MOV)  => a
    | (opcode === Op.V_SEL)  => Signal.mux cNonZero a b

/-- Synthesizable 32-bit Scalar ALU (`Op.S_ADD .. Op.S_CMP_LT`). -/
def saluSig {dom : DomainConfig}
    (opcode : Signal dom (BitVec 8))
    (a b : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  let shamt32 : Signal dom (BitVec 32) := (0#27 : BitVec 27) ++ (b.map (BitVec.extractLsb' 0 5 ·))
  let isEq  := a === b
  let isSlt := Signal.slt a b
  hw_cond (Signal.lit dom 0#32)
    | (opcode === Op.S_ADD)    => a + b
    | (opcode === Op.S_SUB)    => a - b
    | (opcode === Op.S_MUL)    => a * b
    | (opcode === Op.S_AND)    => a &&& b
    | (opcode === Op.S_OR)     => a ||| b
    | (opcode === Op.S_XOR)    => a ^^^ b
    | (opcode === Op.S_SHL)    => a <<< shamt32
    | (opcode === Op.S_SHR)    => a >>> shamt32
    | (opcode === Op.S_MOV)    => a
    | (opcode === Op.S_CMP_EQ) => Signal.mux isEq (Signal.lit dom 1#32) (Signal.lit dom 0#32)
    | (opcode === Op.S_CMP_LT) => Signal.mux isSlt (Signal.lit dom 1#32) (Signal.lit dom 0#32)

/-- Synthesizable inline constant evaluator (`192..255`, including `0xFF = LANE_ID`). -/
def evalInlineConstSig {dom : DomainConfig}
    (opnd : Signal dom (BitVec 8))
    (laneId : Signal dom (BitVec 32)) : Signal dom (BitVec 32) :=
  -- 192..223: 0b110_xxxxx -> zeroExtend 32 xxxxx
  let isSmallPos := (opnd.map (BitVec.extractLsb' 5 3 ·)) === (0b110#3 : BitVec 3)
  let smallPos32 : Signal dom (BitVec 32) := (0#27 : BitVec 27) ++ (opnd.map (BitVec.extractLsb' 0 5 ·))
  -- 224..239: 0b1110_xxxx -> -16..-1 (0xFFFFFFF0 | xxxx)
  let isSmallNeg := (opnd.map (BitVec.extractLsb' 4 4 ·)) === (0b1110#4 : BitVec 4)
  let smallNeg32 : Signal dom (BitVec 32) := (0xFFFFFFF#28 : BitVec 28) ++ (opnd.map (BitVec.extractLsb' 0 4 ·))
  hw_cond (Signal.lit dom 0#32)
    | isSmallPos               => smallPos32
    | isSmallNeg               => smallNeg32
    | (opnd === (240#8 : BitVec 8)) => Signal.lit dom 32#32
    | (opnd === (241#8 : BitVec 8)) => Signal.lit dom 64#32
    | (opnd === (242#8 : BitVec 8)) => Signal.lit dom 128#32
    | (opnd === (243#8 : BitVec 8)) => Signal.lit dom 256#32
    | (opnd === (244#8 : BitVec 8)) => Signal.lit dom 512#32
    | (opnd === (245#8 : BitVec 8)) => Signal.lit dom 1024#32
    | (opnd === (246#8 : BitVec 8)) => Signal.lit dom 0x3F800000#32
    | (opnd === (247#8 : BitVec 8)) => Signal.lit dom 0x3F000000#32
    | (opnd === (248#8 : BitVec 8)) => Signal.lit dom 0xBF800000#32
    | (opnd === (249#8 : BitVec 8)) => Signal.lit dom 0x40000000#32
    | (opnd === (255#8 : BitVec 8)) => laneId

/-- Synthesizable effective active lane mask (`EXEC` + 3-bit `pred`). -/
def activeMaskSig {dom : DomainConfig}
    (execMask p1 p2 p3 : Signal dom (BitVec 4))
    (pred : Signal dom (BitVec 3)) : Signal dom (BitVec 4) :=
  hw_cond (execMask &&& (~~~p3))
    | (pred === Pred.exec)    => execMask
    | (pred === Pred.uniform) => Signal.lit dom 0xF#4
    | (pred === Pred.p1)      => execMask &&& p1
    | (pred === Pred.notP1)   => execMask &&& (~~~p1)
    | (pred === Pred.p2)      => execMask &&& p2
    | (pred === Pred.notP2)   => execMask &&& (~~~p2)
    | (pred === Pred.p3)      => execMask &&& p3

end LambdaGPU.RTL
