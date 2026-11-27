import LambdaGPU.HDL.BF16

/-!
# λISA-64 — Zero-Compromise 64-Bit Native GPU Instruction Set Architecture

Bit layout (64 bits, fixed width):
```
[63:60] waitMask (4)  — SASS-style wait bitmask over async barriers B0..B3
[59:58] depBar   (2)  — barrier tag B0..B3 for async ops (LDG/STG/DMA/WMMA)
[57:55] pred     (3)  — 0=EXEC, 1=UNIFORM, 2/3=P1/!P1, 4/5=P2/!P2, 6/7=P3/!P3
[54:47] opcode   (8)  — orthogonal Scalar / Vector / Memory / Tile / Matrix op
[46:40] dst      (7)  — VGPR (0..127), SGPR (0..63), Pred (0..3), TMEM/TQ (0..3)
[39:32] src0     (8)  — unified operand (0..127=VGPR, 128..191=SGPR, 192..255=const/LANE_ID)
[31:24] src1     (8)  — unified operand (or imm32[31:24] for MOVI)
[23:16] src2     (8)  — unified operand (or imm32[23:16] for MOVI)
[15:0]  imm16    (16) — signed imm16 / branch PC / shfl mode (or imm32[15:0] for MOVI)
```
-/

namespace LambdaGPU.ISA

/-- Raw 64-bit instruction fields, in exact bijection with `BitVec 64`. -/
structure InstrWord where
  waitMask : BitVec 4  := 0#4
  depBar   : BitVec 2  := 0#2
  pred     : BitVec 3  := 0#3
  opcode   : BitVec 8  := 0#8
  dst      : BitVec 7  := 0#7
  src0     : BitVec 8  := 0#8
  src1     : BitVec 8  := 0#8
  src2     : BitVec 8  := 0#8
  imm16    : BitVec 16 := 0#16
  deriving Repr, DecidableEq, Inhabited

/-- Encode an `InstrWord` into its exact 64-bit machine word. -/
@[inline]
def encodeRaw (w : InstrWord) : BitVec 64 :=
  w.waitMask ++ w.depBar ++ w.pred ++ w.opcode ++ w.dst ++ w.src0 ++ w.src1 ++ w.src2 ++ w.imm16

/-- Decode a 64-bit machine word into an `InstrWord`. -/
@[inline]
def decodeRaw (bits : BitVec 64) : InstrWord :=
  { waitMask := BitVec.extractLsb' 60 4 bits
    depBar   := BitVec.extractLsb' 58 2 bits
    pred     := BitVec.extractLsb' 55 3 bits
    opcode   := BitVec.extractLsb' 47 8 bits
    dst      := BitVec.extractLsb' 40 7 bits
    src0     := BitVec.extractLsb' 32 8 bits
    src1     := BitVec.extractLsb' 24 8 bits
    src2     := BitVec.extractLsb' 16 8 bits
    imm16    := BitVec.extractLsb' 0 16 bits }

/-- Full 32-bit immediate stored across `src1 ++ src2 ++ imm16` for `S_MOVI` / `V_MOVI`. -/
@[inline]
def InstrWord.imm32 (w : InstrWord) : BitVec 32 :=
  w.src1 ++ w.src2 ++ w.imm16

/-- Sign-extend `imm16` to 32 bits. -/
@[inline]
def InstrWord.simm16 (w : InstrWord) : BitVec 32 :=
  BitVec.signExtend 32 w.imm16

-- Predication mode constants (3-bit field).
namespace Pred
  def exec    : BitVec 3 := 0#3  -- active = EXEC
  def uniform : BitVec 3 := 1#3  -- ignore EXEC (always run scalar/control)
  def p1      : BitVec 3 := 2#3  -- active = EXEC &&& P1
  def notP1   : BitVec 3 := 3#3  -- active = EXEC &&& ~~~P1
  def p2      : BitVec 3 := 4#3  -- active = EXEC &&& P2
  def notP2   : BitVec 3 := 5#3  -- active = EXEC &&& ~~~P2
  def p3      : BitVec 3 := 6#3  -- active = EXEC &&& P3
  def notP3   : BitVec 3 := 7#3  -- active = EXEC &&& ~~~P3
end Pred

-- Special SGPR indices (0..63).
namespace SReg
  def zero     : Nat := 0   -- hardwired 0
  def exec     : Nat := 1   -- active lane mask (EXEC)
  def warpId   : Nat := 2   -- read-only warp ID
  def blockId  : Nat := 3   -- read-only block ID
  def blockDim : Nat := 4   -- read-only block dim (warps * lanes)
  def gridDim  : Nat := 5   -- read-only grid dim (blocks)
  def coreId   : Nat := 6   -- read-only core ID
  def cycle    : Nat := 7   -- read-only cycle counter
end SReg

-- Unified 8-bit source operand encoding helpers.
namespace Opnd
  /-- Vector register `v0..v127` (`0..127`). -/
  def v (idx : Nat) : BitVec 8 := BitVec.ofNat 8 (idx % 128)
  /-- Scalar register `s0..s63` (`128..191`). -/
  def s (idx : Nat) : BitVec 8 := BitVec.ofNat 8 (128 + idx % 64)
  /-- Inline small unsigned constant `0..31` (`192..223`). -/
  def uconst (n : Nat) : BitVec 8 := BitVec.ofNat 8 (192 + n % 32)
  /-- Inline negative constant `-16..-1` (`224..239`). -/
  def nconst (neg : Int) : BitVec 8 :=
    let k := (240 + neg).toNat
    BitVec.ofNat 8 (if k < 224 then 224 else if k > 239 then 239 else k)
  /-- Special per-lane `LANE_ID` (`0..L-1`), encoded as `0xFF`. -/
  def laneId : BitVec 8 := 255#8

  def isVgpr  (o : BitVec 8) : Bool := o.toNat < 128
  def isSgpr  (o : BitVec 8) : Bool := 128 ≤ o.toNat && o.toNat < 192
  def isConst (o : BitVec 8) : Bool := 192 ≤ o.toNat

  /-- Pure evaluation of inline constants (`192..255`) for a given lane. -/
  def evalInlineConst (o : BitVec 8) (lane : BitVec 32) : BitVec 32 :=
    let n := o.toNat
    if n < 224 then
      BitVec.ofNat 32 (n - 192)
    else if n < 240 then
      -- 224 -> -16, ..., 239 -> -1
      BitVec.ofInt 32 ((n : Int) - 240)
    else if n == 240 then 32#32
    else if n == 241 then 64#32
    else if n == 242 then 128#32
    else if n == 243 then 256#32
    else if n == 244 then 512#32
    else if n == 245 then 1024#32
    else if n == 246 then 0x3F800000#32  -- 1.0f
    else if n == 247 then 0x3F000000#32  -- 0.5f
    else if n == 248 then 0xBF800000#32  -- -1.0f
    else if n == 249 then 0x40000000#32  -- 2.0f
    else if n == 255 then lane           -- LANE_ID
    else 0#32
end Opnd

-- Orthogonal 8-bit opcodes for λISA-64.
namespace Op
  -- Scalar & Control (0x00..0x1F)
  def NOP            : BitVec 8 := 0x00#8
  def S_ADD          : BitVec 8 := 0x01#8
  def S_SUB          : BitVec 8 := 0x02#8
  def S_MUL          : BitVec 8 := 0x03#8
  def S_AND          : BitVec 8 := 0x04#8
  def S_OR           : BitVec 8 := 0x05#8
  def S_XOR          : BitVec 8 := 0x06#8
  def S_SHL          : BitVec 8 := 0x07#8
  def S_SHR          : BitVec 8 := 0x08#8
  def S_MOV          : BitVec 8 := 0x09#8
  def S_MOVI         : BitVec 8 := 0x0A#8
  def S_CMP_EQ       : BitVec 8 := 0x0B#8
  def S_CMP_LT       : BitVec 8 := 0x0C#8
  def S_AND_SAVEEXEC : BitVec 8 := 0x0D#8
  def S_OR_EXEC      : BitVec 8 := 0x0E#8
  def S_XOR_EXEC     : BitVec 8 := 0x0F#8
  def S_JMP          : BitVec 8 := 0x10#8
  def S_BR_Z         : BitVec 8 := 0x11#8
  def S_BR_NZ        : BitVec 8 := 0x12#8
  def S_BR_EXECZ     : BitVec 8 := 0x13#8
  def S_BAR          : BitVec 8 := 0x14#8
  def S_END          : BitVec 8 := 0x1F#8

  -- Vector SIMT & ML ALU (0x20..0x4F)
  def V_ADD          : BitVec 8 := 0x20#8
  def V_SUB          : BitVec 8 := 8#8 * 4#8 + 1#8 -- 0x21
  def V_MUL          : BitVec 8 := 0x22#8
  def V_MAC          : BitVec 8 := 0x23#8
  def V_DP4A         : BitVec 8 := 0x24#8
  def V_AND          : BitVec 8 := 0x25#8
  def V_OR           : BitVec 8 := 0x26#8
  def V_XOR          : BitVec 8 := 0x27#8
  def V_SHL          : BitVec 8 := 0x28#8
  def V_SHR          : BitVec 8 := 0x29#8
  def V_SRA          : BitVec 8 := 0x2A#8
  def V_MIN          : BitVec 8 := 0x2B#8
  def V_MAX          : BitVec 8 := 0x2C#8
  def V_MOV          : BitVec 8 := 0x2D#8
  def V_MOVI         : BitVec 8 := 0x2E#8
  def V_SEL          : BitVec 8 := 0x2F#8
  def V_CMP_EQ       : BitVec 8 := 0x30#8
  def V_CMP_LT       : BitVec 8 := 0x31#8
  def V_CMP_ULT      : BitVec 8 := 0x32#8
  def V_SHFL         : BitVec 8 := 0x33#8
  def V_BF16_MAC     : BitVec 8 := 0x34#8
  def V_BF16_RELU    : BitVec 8 := 0x35#8
  def V_BF16_MAX     : BitVec 8 := 0x36#8
  def V_FP32_TO_BF16 : BitVec 8 := 0x37#8
  def V_BF16_TO_FP32 : BitVec 8 := 0x38#8
  def V_FP32_MAX     : BitVec 8 := 0x39#8
  def V_BF16_EXP2    : BitVec 8 := 0x3A#8
  def V_BF16_RCP     : BitVec 8 := 0x3B#8
  def V_BF16_ADD     : BitVec 8 := 0x3C#8
  def V_BF16_SUB     : BitVec 8 := 0x3D#8
  def V_BF16_MUL     : BitVec 8 := 0x3E#8

  -- Memory (0x50..0x5F)
  def LDG            : BitVec 8 := 0x50#8
  def STG            : BitVec 8 := 0x51#8
  def LDS            : BitVec 8 := 0x52#8
  def STS            : BitVec 8 := 0x53#8
  def FENCE          : BitVec 8 := 0x54#8

  -- Tile Dataflow & Matrix (0x60..0x6F)
  def DMA_PUSH       : BitVec 8 := 0x60#8
  def DMA_POP        : BitVec 8 := 0x61#8
  def W_MMA_I8       : BitVec 8 := 0x62#8
  def W_MMA_BF16     : BitVec 8 := 0x63#8
  def T_CLEAR        : BitVec 8 := 0x64#8
  def T_MOV          : BitVec 8 := 0x65#8
  def TILE_SEND      : BitVec 8 := 0x66#8
  def W_MMA_BF16_F32 : BitVec 8 := 0x67#8
end Op

/-- Packed 4×INT8 signed dot-product accumulate (`DP4A`).
    Computes `acc + ∑_{k=0..3} sext32(a_byte[k]) * sext32(b_byte[k])`. -/
def dp4aSpec (a b acc : BitVec 32) : BitVec 32 :=
  let a0 := BitVec.signExtend 32 (BitVec.extractLsb' 0 8 a)
  let a1 := BitVec.signExtend 32 (BitVec.extractLsb' 8 8 a)
  let a2 := BitVec.signExtend 32 (BitVec.extractLsb' 16 8 a)
  let a3 := BitVec.signExtend 32 (BitVec.extractLsb' 24 8 a)
  let b0 := BitVec.signExtend 32 (BitVec.extractLsb' 0 8 b)
  let b1 := BitVec.signExtend 32 (BitVec.extractLsb' 8 8 b)
  let b2 := BitVec.signExtend 32 (BitVec.extractLsb' 16 8 b)
  let b3 := BitVec.signExtend 32 (BitVec.extractLsb' 24 8 b)
  acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3

/-- Pure specification of the 32-bit Vector ALU (for a single lane). -/
def valuSpec (opcode : BitVec 8) (a b c : BitVec 32) : BitVec 32 :=
  let shamt := BitVec.extractLsb' 0 5 b
  if opcode == Op.V_ADD then a + b
  else if opcode == Op.V_SUB then a - b
  else if opcode == Op.V_MUL then a * b
  else if opcode == Op.V_MAC then a * b + c
  else if opcode == Op.V_DP4A then dp4aSpec a b c
  else if opcode == Op.V_AND then a &&& b
  else if opcode == Op.V_OR then a ||| b
  else if opcode == Op.V_XOR then a ^^^ b
  else if opcode == Op.V_SHL then a <<< shamt.toNat
  else if opcode == Op.V_SHR then a >>> shamt.toNat
  else if opcode == Op.V_SRA then BitVec.sshiftRight a shamt.toNat
  else if opcode == Op.V_MIN then if BitVec.slt a b then a else b
  else if opcode == Op.V_MAX then if BitVec.slt a b then b else a
  else if opcode == Op.V_MOV then a
  else if opcode == Op.V_SEL then if c != 0#32 then a else b
  else if opcode == Op.V_BF16_RELU then
    if BitVec.extractLsb' 15 1 a == 1#1 then 0#32 else BitVec.zeroExtend 32 (BitVec.extractLsb' 0 16 a)
  else if opcode == Op.V_BF16_MAX then
    let sA := BitVec.extractLsb' 15 1 a == 1#1
    let sB := BitVec.extractLsb' 15 1 b == 1#1
    let mA := BitVec.extractLsb' 0 15 a
    let mB := BitVec.extractLsb' 0 15 b
    let aGeB := if sA != sB then !sA else if !sA then !(BitVec.ult mA mB) else BitVec.ult mA mB
    BitVec.zeroExtend 32 (BitVec.extractLsb' 0 16 (if aGeB then a else b))
  else if opcode == Op.V_FP32_TO_BF16 then
    BitVec.zeroExtend 32 (BitVec.extractLsb' 16 16 a)
  else if opcode == Op.V_BF16_TO_FP32 then
    (BitVec.extractLsb' 0 16 a) ++ 0#16
  else if opcode == Op.V_FP32_MAX then
    let sA := BitVec.extractLsb' 31 1 a == 1#1
    let sB := BitVec.extractLsb' 31 1 b == 1#1
    let mA := BitVec.extractLsb' 0 31 a
    let mB := BitVec.extractLsb' 0 31 b
    let aGeB := if sA != sB then !sA else if !sA then !(BitVec.ult mA mB) else BitVec.ult mA mB
    if aGeB then a else b
  else if opcode == Op.V_BF16_EXP2 then
    BitVec.zeroExtend 32 (LambdaGPU.HDL.BF16.bf16Exp2Spec (BitVec.extractLsb' 0 16 a))
  else if opcode == Op.V_BF16_RCP then
    BitVec.zeroExtend 32 (LambdaGPU.HDL.BF16.bf16RcpSpec (BitVec.extractLsb' 0 16 a))
  else if opcode == Op.V_BF16_ADD then
    BitVec.zeroExtend 32 (LambdaGPU.HDL.BF16.bf16AddSpec (BitVec.extractLsb' 0 16 a) (BitVec.extractLsb' 0 16 b))
  else if opcode == Op.V_BF16_SUB then
    BitVec.zeroExtend 32 (LambdaGPU.HDL.BF16.bf16AddSpec (BitVec.extractLsb' 0 16 a) (BitVec.extractLsb' 0 16 b ^^^ 0x8000#16))
  else if opcode == Op.V_BF16_MUL then
    BitVec.zeroExtend 32 (LambdaGPU.HDL.BF16.bf16MulSpec (BitVec.extractLsb' 0 16 a) (BitVec.extractLsb' 0 16 b))
  else 0#32

/-- Pure specification of the 32-bit Scalar ALU. -/
def saluSpec (opcode : BitVec 8) (a b : BitVec 32) : BitVec 32 :=
  let shamt := BitVec.extractLsb' 0 5 b
  if opcode == Op.S_ADD then a + b
  else if opcode == Op.S_SUB then a - b
  else if opcode == Op.S_MUL then a * b
  else if opcode == Op.S_AND then a &&& b
  else if opcode == Op.S_OR then a ||| b
  else if opcode == Op.S_XOR then a ^^^ b
  else if opcode == Op.S_SHL then a <<< shamt.toNat
  else if opcode == Op.S_SHR then a >>> shamt.toNat
  else if opcode == Op.S_MOV then a
  else if opcode == Op.S_CMP_EQ then if a == b then 1#32 else 0#32
  else if opcode == Op.S_CMP_LT then if BitVec.slt a b then 1#32 else 0#32
  else 0#32

/-- Pure effective active lane mask calculation (`EXEC` + 3-bit `pred`). -/
def computeActiveMask (execMask p1 p2 p3 : BitVec 32) (pred : BitVec 3) (allLanes : BitVec 32) : BitVec 32 :=
  if pred == Pred.exec then execMask
  else if pred == Pred.uniform then allLanes
  else if pred == Pred.p1 then execMask &&& p1
  else if pred == Pred.notP1 then execMask &&& (~~~p1)
  else if pred == Pred.p2 then execMask &&& p2
  else if pred == Pred.notP2 then execMask &&& (~~~p2)
  else if pred == Pred.p3 then execMask &&& p3
  else execMask &&& (~~~p3)

end LambdaGPU.ISA
