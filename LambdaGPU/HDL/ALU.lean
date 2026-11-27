import LambdaHDL
import LambdaGPU.Spec.ISA
import LambdaGPU.HDL.BF16

/-!
# Synthesizable λ-GPU Scalar & Vector ALUs on `lambda-hdl` (`LambdaGPU.HDL.ALU`)

100% pure `LambdaHDL.HExpr` — ZERO Sparkle, ZERO `MetaM` scraping,
unconditionally optimizable via `LambdaHDL.Proofs.eval_opt`, and
proved bit-exact against `LambdaGPU.Spec.ISA` in `ALUProofs.lean`.
-/

namespace LambdaGPU.HDL

open LambdaHDL HExpr
open LambdaGPU.ISA
open LambdaGPU.HDL.BF16

/-- Packed 4×INT8 signed dot-product accumulate (`V_DP4A`) in pure `HExpr`. -/
def dp4aExpr (a b acc : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let a0 := HExpr.bvSext (HExpr.bvSlice a 0 8) 32
  let a1 := HExpr.bvSext (HExpr.bvSlice a 8 8) 32
  let a2 := HExpr.bvSext (HExpr.bvSlice a 16 8) 32
  let a3 := HExpr.bvSext (HExpr.bvSlice a 24 8) 32
  let b0 := HExpr.bvSext (HExpr.bvSlice b 0 8) 32
  let b1 := HExpr.bvSext (HExpr.bvSlice b 8 8) 32
  let b2 := HExpr.bvSext (HExpr.bvSlice b 16 8) 32
  let b3 := HExpr.bvSext (HExpr.bvSlice b 24 8) 32
  acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3

/-- Synthesizable 32-bit Vector Lane ALU (`Op.V_ADD .. Op.V_SEL`). -/
def valuExpr (opcode : HExpr (.bv 8)) (a b c : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let shamt := HExpr.bvSlice b 0 5
  let isSlt := HExpr.bvSlt a b
  let cNZ   := ~~~(c === .litBV (0#32))
  HExpr.priorityMux [
    (opcode === .litBV Op.V_ADD,  a + b),
    (opcode === .litBV Op.V_SUB,  a - b),
    (opcode === .litBV Op.V_MUL,  a * b),
    (opcode === .litBV Op.V_MAC,  a * b + c),
    (opcode === .litBV Op.V_DP4A, dp4aExpr a b c),
    (opcode === .litBV Op.V_AND,  a &&& b),
    (opcode === .litBV Op.V_OR,   a ||| b),
    (opcode === .litBV Op.V_XOR,  a ^^^ b),
    (opcode === .litBV Op.V_SHL,  a <<< shamt),
    (opcode === .litBV Op.V_SHR,  a >>> shamt),
    (opcode === .litBV Op.V_SRA,  HExpr.bvAshr a shamt),
    (opcode === .litBV Op.V_MIN,  .mux isSlt a b),
    (opcode === .litBV Op.V_MAX,  .mux isSlt b a),
    (opcode === .litBV Op.V_MOV,  a),
    (opcode === .litBV Op.V_SEL,  .mux cNZ a b),
    (opcode === .litBV Op.V_BF16_RELU,
      .mux (HExpr.bvSlice a 15 1 === .litBV 1#1) (.litBV 0#32) (HExpr.bvZext (HExpr.bvSlice a 0 16) 32)),
    (opcode === .litBV Op.V_BF16_MAX,
      let sA := HExpr.bvSlice a 15 1 === .litBV 1#1
      let sB := HExpr.bvSlice b 15 1 === .litBV 1#1
      let mA := HExpr.bvSlice a 0 15
      let mB := HExpr.bvSlice b 0 15
      let aGeB := .mux (.bXor sA sB) (~~~sA) (.mux (~~~sA) (~~~(HExpr.bvUlt mA mB)) (HExpr.bvUlt mA mB))
      HExpr.bvZext (HExpr.bvSlice (.mux aGeB a b) 0 16) 32),
    (opcode === .litBV Op.V_FP32_TO_BF16,
      HExpr.bvZext (HExpr.bvSlice a 16 16) 32),
    (opcode === .litBV Op.V_BF16_TO_FP32,
      HExpr.bvCat (HExpr.bvSlice a 0 16) (.litBV 0#16)),
    (opcode === .litBV Op.V_FP32_MAX,
      let sA := HExpr.bvSlice a 31 1 === .litBV 1#1
      let sB := HExpr.bvSlice b 31 1 === .litBV 1#1
      let mA := HExpr.bvSlice a 0 31
      let mB := HExpr.bvSlice b 0 31
      let aGeB := .mux (.bXor sA sB) (~~~sA) (.mux (~~~sA) (~~~(HExpr.bvUlt mA mB)) (HExpr.bvUlt mA mB))
      .mux aGeB a b),
    (opcode === .litBV Op.V_BF16_EXP2,
      HExpr.bvZext (bf16Exp2Expr (HExpr.bvSlice a 0 16)) 32),
    (opcode === .litBV Op.V_BF16_RCP,
      HExpr.bvZext (bf16RcpExpr (HExpr.bvSlice a 0 16)) 32),
    (opcode === .litBV Op.V_BF16_ADD,
      HExpr.bvZext (bf16AddExpr (HExpr.bvSlice a 0 16) (HExpr.bvSlice b 0 16)) 32),
    (opcode === .litBV Op.V_BF16_SUB,
      HExpr.bvZext (bf16AddExpr (HExpr.bvSlice a 0 16) (HExpr.bvSlice b 0 16 ^^^ .litBV 0x8000#16)) 32),
    (opcode === .litBV Op.V_BF16_MUL,
      HExpr.bvZext (bf16MulExpr (HExpr.bvSlice a 0 16) (HExpr.bvSlice b 0 16)) 32)
  ] (.litBV (0#32))

/-- Packed 4×INT8 signed dot-product (`∑ a_byte[k] * b_byte[k]`, without `acc`) for Stage EX0. -/
def dp4aDotExpr (a b : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let a0 := HExpr.bvSext (HExpr.bvSlice a 0 8) 32
  let a1 := HExpr.bvSext (HExpr.bvSlice a 8 8) 32
  let a2 := HExpr.bvSext (HExpr.bvSlice a 16 8) 32
  let a3 := HExpr.bvSext (HExpr.bvSlice a 24 8) 32
  let b0 := HExpr.bvSext (HExpr.bvSlice b 0 8) 32
  let b1 := HExpr.bvSext (HExpr.bvSlice b 8 8) 32
  let b2 := HExpr.bvSext (HExpr.bvSlice b 16 8) 32
  let b3 := HExpr.bvSext (HExpr.bvSlice b 24 8) 32
  a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3

/-- **6-Stage Pipelined EX1 Vector Lane ALU (ZERO Multipliers!)**:
    Accepts pre-computed registered products `mulAB` (`a * b`), `dpDot` (`dp4aDot a b`),
    and wire-factored BF16 ML/Softmax results (`bfExp2`, `bfRcp`, `bfAddSub`, `bfMul`) —
    keeping Stage EX1 100% multiplier-free and strictly linear-size!
    Proved bit-exact against `valuSpec` in `ALUProofs.valuFromMulExpr_eval_eq_spec`! -/
def valuFromMulExpr (opcode : HExpr (.bv 8)) (a b c mulAB dpDot : HExpr (.bv 32))
    (bfExp2 bfRcp bfAddSub bfMul : HExpr (.bv 16)) : HExpr (.bv 32) :=
  let shamt := HExpr.bvSlice b 0 5
  let isSlt := HExpr.bvSlt a b
  let cNZ   := ~~~(c === .litBV (0#32))
  HExpr.priorityMux [
    (opcode === .litBV Op.V_ADD,  a + b),
    (opcode === .litBV Op.V_SUB,  a - b),
    (opcode === .litBV Op.V_MUL,  mulAB),
    (opcode === .litBV Op.V_MAC,  mulAB + c),
    (opcode === .litBV Op.V_DP4A, c + dpDot),
    (opcode === .litBV Op.V_AND,  a &&& b),
    (opcode === .litBV Op.V_OR,   a ||| b),
    (opcode === .litBV Op.V_XOR,  a ^^^ b),
    (opcode === .litBV Op.V_SHL,  a <<< shamt),
    (opcode === .litBV Op.V_SHR,  a >>> shamt),
    (opcode === .litBV Op.V_SRA,  HExpr.bvAshr a shamt),
    (opcode === .litBV Op.V_MIN,  .mux isSlt a b),
    (opcode === .litBV Op.V_MAX,  .mux isSlt b a),
    (opcode === .litBV Op.V_MOV,  a),
    (opcode === .litBV Op.V_SEL,  .mux cNZ a b),
    (opcode === .litBV Op.V_BF16_RELU,
      .mux (HExpr.bvSlice a 15 1 === .litBV 1#1) (.litBV 0#32) (HExpr.bvZext (HExpr.bvSlice a 0 16) 32)),
    (opcode === .litBV Op.V_BF16_MAX,
      let sA := HExpr.bvSlice a 15 1 === .litBV 1#1
      let sB := HExpr.bvSlice b 15 1 === .litBV 1#1
      let mA := HExpr.bvSlice a 0 15
      let mB := HExpr.bvSlice b 0 15
      let aGeB := .mux (.bXor sA sB) (~~~sA) (.mux (~~~sA) (~~~(HExpr.bvUlt mA mB)) (HExpr.bvUlt mA mB))
      HExpr.bvZext (HExpr.bvSlice (.mux aGeB a b) 0 16) 32),
    (opcode === .litBV Op.V_FP32_TO_BF16,
      HExpr.bvZext (HExpr.bvSlice a 16 16) 32),
    (opcode === .litBV Op.V_BF16_TO_FP32,
      HExpr.bvCat (HExpr.bvSlice a 0 16) (.litBV 0#16)),
    (opcode === .litBV Op.V_FP32_MAX,
      let sA := HExpr.bvSlice a 31 1 === .litBV 1#1
      let sB := HExpr.bvSlice b 31 1 === .litBV 1#1
      let mA := HExpr.bvSlice a 0 31
      let mB := HExpr.bvSlice b 0 31
      let aGeB := .mux (.bXor sA sB) (~~~sA) (.mux (~~~sA) (~~~(HExpr.bvUlt mA mB)) (HExpr.bvUlt mA mB))
      .mux aGeB a b),
    (opcode === .litBV Op.V_BF16_EXP2, HExpr.bvZext bfExp2 32),
    (opcode === .litBV Op.V_BF16_RCP,  HExpr.bvZext bfRcp 32),
    (opcode === .litBV Op.V_BF16_ADD,  HExpr.bvZext bfAddSub 32),
    (opcode === .litBV Op.V_BF16_SUB,  HExpr.bvZext bfAddSub 32),
    (opcode === .litBV Op.V_BF16_MUL,  HExpr.bvZext bfMul 32)
  ] (.litBV (0#32))

/-- **5-Stage Pipelined EX1 Scalar ALU (ZERO Multipliers!)**:
    Accepts pre-computed registered product `mulAB` (`a * b`) from Stage EX0. -/
def saluFromMulExpr (opcode : HExpr (.bv 8)) (a b mulAB : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let shamt := HExpr.bvSlice b 0 5
  HExpr.priorityMux [
    (opcode === .litBV Op.S_ADD,    a + b),
    (opcode === .litBV Op.S_SUB,    a - b),
    (opcode === .litBV Op.S_MUL,    mulAB),
    (opcode === .litBV Op.S_AND,    a &&& b),
    (opcode === .litBV Op.S_OR,     a ||| b),
    (opcode === .litBV Op.S_XOR,    a ^^^ b),
    (opcode === .litBV Op.S_SHL,    a <<< shamt),
    (opcode === .litBV Op.S_SHR,    a >>> shamt),
    (opcode === .litBV Op.S_MOV,    a),
    (opcode === .litBV Op.S_CMP_EQ, .mux (a === b) (.litBV (1#32)) (.litBV (0#32))),
    (opcode === .litBV Op.S_CMP_LT, .mux (HExpr.bvSlt a b) (.litBV (1#32)) (.litBV (0#32)))
  ] (.litBV (0#32))

/-- Synthesizable 32-bit Scalar ALU (`Op.S_ADD .. Op.S_CMP_LT`). -/
def saluExpr (opcode : HExpr (.bv 8)) (a b : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let shamt := HExpr.bvSlice b 0 5
  HExpr.priorityMux [
    (opcode === .litBV Op.S_ADD,    a + b),
    (opcode === .litBV Op.S_SUB,    a - b),
    (opcode === .litBV Op.S_MUL,    a * b),
    (opcode === .litBV Op.S_AND,    a &&& b),
    (opcode === .litBV Op.S_OR,     a ||| b),
    (opcode === .litBV Op.S_XOR,    a ^^^ b),
    (opcode === .litBV Op.S_SHL,    a <<< shamt),
    (opcode === .litBV Op.S_SHR,    a >>> shamt),
    (opcode === .litBV Op.S_MOV,    a),
    (opcode === .litBV Op.S_CMP_EQ, .mux (a === b) (.litBV (1#32)) (.litBV (0#32))),
    (opcode === .litBV Op.S_CMP_LT, .mux (HExpr.bvSlt a b) (.litBV (1#32)) (.litBV (0#32)))
  ] (.litBV (0#32))

/-- Synthesizable unified inline constant evaluator (`192..255`, including `0xFF = LANE_ID`). -/
def evalInlineConstExpr (opnd : HExpr (.bv 8)) (laneId : HExpr (.bv 32)) : HExpr (.bv 32) :=
  let isSmallPos := HExpr.bvSlice opnd 5 3 === .litBV (0b110#3)
  let smallPos32 := HExpr.bvZext (HExpr.bvSlice opnd 0 5) 32
  let isSmallNeg := HExpr.bvSlice opnd 4 4 === .litBV (0b1110#4)
  let smallNeg32 := HExpr.bvCat (HExpr.litBV (0xFFFFFFF#28)) (HExpr.bvSlice opnd 0 4)
  HExpr.priorityMux [
    (isSmallPos,                 smallPos32),
    (isSmallNeg,                 smallNeg32),
    (opnd === .litBV (240#8),    .litBV (32#32)),
    (opnd === .litBV (241#8),    .litBV (64#32)),
    (opnd === .litBV (242#8),    .litBV (128#32)),
    (opnd === .litBV (243#8),    .litBV (256#32)),
    (opnd === .litBV (244#8),    .litBV (512#32)),
    (opnd === .litBV (245#8),    .litBV (1024#32)),
    (opnd === .litBV (246#8),    .litBV (0x3F800000#32)),
    (opnd === .litBV (247#8),    .litBV (0x3F000000#32)),
    (opnd === .litBV (248#8),    .litBV (0xBF800000#32)),
    (opnd === .litBV (249#8),    .litBV (0x40000000#32)),
    (opnd === .litBV (255#8),    laneId)
  ] (.litBV (0#32))

/-- Synthesizable effective 4-lane active mask (`EXEC` + 3-bit `pred`). -/
def activeMaskExpr (execMask p1 p2 p3 : HExpr (.bv 4)) (pred : HExpr (.bv 3)) : HExpr (.bv 4) :=
  HExpr.priorityMux [
    (pred === .litBV Pred.exec,    execMask),
    (pred === .litBV Pred.uniform, .litBV (0xF#4)),
    (pred === .litBV Pred.p1,      execMask &&& p1),
    (pred === .litBV Pred.notP1,   execMask &&& ~~~p1),
    (pred === .litBV Pred.p2,      execMask &&& p2),
    (pred === .litBV Pred.notP2,   execMask &&& ~~~p2),
    (pred === .litBV Pred.p3,      execMask &&& p3)
  ] (execMask &&& ~~~p3)

end LambdaGPU.HDL
