import LambdaGPU.Spec.ISA

/-!
# Embedded Lean Assembler for λISA-64 (`LambdaGPU.Spec.Asm`)

Provides ergonomic, type-checked constructors for writing λ-GPU kernels
directly in Lean 4, with automatic `MOVI` 32-bit immediate packing and
SASS barrier / predicate modifiers.
-/

namespace LambdaGPU.Asm

open LambdaGPU.ISA

/-- Helper to pack a 32-bit immediate into `src1 ++ src2 ++ imm16`. -/
def mkMovi (op : BitVec 8) (dst : Nat) (val : BitVec 32)
    (pred : BitVec 3 := Pred.exec) (waitMask : BitVec 4 := 0#4) : InstrWord :=
  { waitMask := waitMask
    pred     := pred
    opcode   := op
    dst      := BitVec.ofNat 7 dst
    src1     := BitVec.extractLsb' 24 8 val
    src2     := BitVec.extractLsb' 16 8 val
    imm16    := BitVec.extractLsb' 0 16 val }

-- Convenient operand shorthands
abbrev v (i : Nat) : BitVec 8 := Opnd.v i
abbrev s (i : Nat) : BitVec 8 := Opnd.s i
abbrev k (n : Nat) : BitVec 8 := Opnd.uconst n
abbrev kn (n : Int) : BitVec 8 := Opnd.nconst n
abbrev laneId : BitVec 8 := Opnd.laneId

-- Scalar & Control instructions
def nop : InstrWord := { opcode := Op.NOP }

def s_add (dst : Nat) (a b : BitVec 8) (pred := Pred.uniform) : InstrWord :=
  { pred, opcode := Op.S_ADD, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def s_sub (dst : Nat) (a b : BitVec 8) (pred := Pred.uniform) : InstrWord :=
  { pred, opcode := Op.S_SUB, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def s_mul (dst : Nat) (a b : BitVec 8) (pred := Pred.uniform) : InstrWord :=
  { pred, opcode := Op.S_MUL, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def s_mov (dst : Nat) (a : BitVec 8) (pred := Pred.uniform) : InstrWord :=
  { pred, opcode := Op.S_MOV, dst := BitVec.ofNat 7 dst, src0 := a }

def s_movi (dst : Nat) (val : BitVec 32) (pred := Pred.uniform) : InstrWord :=
  mkMovi Op.S_MOVI dst val pred

def s_cmp_lt (dst : Nat) (a b : BitVec 8) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_CMP_LT, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def s_cmp_eq (dst : Nat) (a b : BitVec 8) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_CMP_EQ, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def s_and_saveexec (dst : Nat) (maskOpnd : BitVec 8) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_AND_SAVEEXEC, dst := BitVec.ofNat 7 dst, src0 := maskOpnd }

def s_or_exec (maskOpnd : BitVec 8) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_OR_EXEC, src0 := maskOpnd }

def s_xor_exec (maskOpnd : BitVec 8) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_XOR_EXEC, src0 := maskOpnd }

def s_jmp (targetPc : Nat) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_JMP, imm16 := BitVec.ofNat 16 targetPc }

def s_br_z (condOpnd : BitVec 8) (targetPc : Nat) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_BR_Z, src0 := condOpnd, imm16 := BitVec.ofNat 16 targetPc }

def s_br_nz (condOpnd : BitVec 8) (targetPc : Nat) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_BR_NZ, src0 := condOpnd, imm16 := BitVec.ofNat 16 targetPc }

def s_br_execz (targetPc : Nat) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_BR_EXECZ, imm16 := BitVec.ofNat 16 targetPc }

def s_bar : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_BAR }

def s_end : InstrWord :=
  { pred := Pred.uniform, opcode := Op.S_END }

-- Vector SIMT & ML instructions
def v_add (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_ADD, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_sub (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_SUB, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_mul (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_MUL, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_mac (dst : Nat) (a b acc : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_MAC, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b, src2 := acc }

def v_dp4a (dst : Nat) (a b acc : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_DP4A, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b, src2 := acc }

def v_mov (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_MOV, dst := BitVec.ofNat 7 dst, src0 := a }

def v_movi (dst : Nat) (val : BitVec 32) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  mkMovi Op.V_MOVI dst val pred waitMask

def v_cmp_lt (predReg : Nat) (a b : BitVec 8) : InstrWord :=
  { pred := Pred.exec, opcode := Op.V_CMP_LT, dst := BitVec.ofNat 7 predReg, src0 := a, src1 := b }

def v_cmp_eq (predReg : Nat) (a b : BitVec 8) : InstrWord :=
  { pred := Pred.exec, opcode := Op.V_CMP_EQ, dst := BitVec.ofNat 7 predReg, src0 := a, src1 := b }

def v_shfl_xor (dst : Nat) (src laneXor : BitVec 8) : InstrWord :=
  { pred := Pred.exec, opcode := Op.V_SHFL, dst := BitVec.ofNat 7 dst, src0 := src, src1 := laneXor, imm16 := 0#16 }

def v_bf16_relu (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_RELU, dst := BitVec.ofNat 7 dst, src0 := a }

def v_bf16_max (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_MAX, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_fp32_to_bf16 (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_FP32_TO_BF16, dst := BitVec.ofNat 7 dst, src0 := a }

def v_bf16_to_fp32 (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_TO_FP32, dst := BitVec.ofNat 7 dst, src0 := a }

def v_fp32_max (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_FP32_MAX, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_bf16_exp2 (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_EXP2, dst := BitVec.ofNat 7 dst, src0 := a }

def v_bf16_rcp (dst : Nat) (a : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_RCP, dst := BitVec.ofNat 7 dst, src0 := a }

def v_bf16_add (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_ADD, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_bf16_sub (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_SUB, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

def v_bf16_mul (dst : Nat) (a b : BitVec 8) (pred := Pred.exec) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred, opcode := Op.V_BF16_MUL, dst := BitVec.ofNat 7 dst, src0 := a, src1 := b }

-- Indexed Global & Shared Memory instructions
def ldg (dst : Nat) (base idx : BitVec 8) (off : Int := 0) (bar : BitVec 2 := 0#2) (waitMask := 0#4) : InstrWord :=
  { waitMask, depBar := bar, pred := Pred.exec, opcode := Op.LDG,
    dst := BitVec.ofNat 7 dst, src0 := base, src1 := idx, imm16 := BitVec.ofInt 16 off }

def stg (base idx val : BitVec 8) (off : Int := 0) (bar : BitVec 2 := 0#2) (waitMask := 0#4) : InstrWord :=
  { waitMask, depBar := bar, pred := Pred.exec, opcode := Op.STG,
    src0 := base, src1 := idx, src2 := val, imm16 := BitVec.ofInt 16 off }

def lds (dst : Nat) (base idx : BitVec 8) (off : Int := 0) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred := Pred.exec, opcode := Op.LDS,
    dst := BitVec.ofNat 7 dst, src0 := base, src1 := idx, imm16 := BitVec.ofInt 16 off }

def sts (base idx val : BitVec 8) (off : Int := 0) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred := Pred.exec, opcode := Op.STS,
    src0 := base, src1 := idx, src2 := val, imm16 := BitVec.ofInt 16 off }

-- Tile Dataflow & Matrix instructions
def dma_push (q : Nat) (gmemBase count : BitVec 8) (stride : Nat := 1) (bar : BitVec 2 := 0#2) : InstrWord :=
  { depBar := bar, pred := Pred.uniform, opcode := Op.DMA_PUSH,
    dst := BitVec.ofNat 7 q, src0 := gmemBase, src1 := count, imm16 := BitVec.ofNat 16 stride }

def t_clear (tReg : Nat) : InstrWord :=
  { pred := Pred.uniform, opcode := Op.T_CLEAR, dst := BitVec.ofNat 7 tReg }

def w_mma_i8 (tReg : Nat) (qA qB : Nat) (waitMask := 0#4) (bar : BitVec 2 := 1#2) : InstrWord :=
  { waitMask, depBar := bar, pred := Pred.uniform, opcode := Op.W_MMA_I8,
    dst := BitVec.ofNat 7 tReg, src0 := BitVec.ofNat 8 qA, src1 := BitVec.ofNat 8 qB }

def w_mma_bf16 (tReg : Nat) (qA qB : Nat) (waitMask := 0#4) (bar : BitVec 2 := 1#2) : InstrWord :=
  { waitMask, depBar := bar, pred := Pred.uniform, opcode := Op.W_MMA_BF16,
    dst := BitVec.ofNat 7 tReg, src0 := BitVec.ofNat 8 qA, src1 := BitVec.ofNat 8 qB }

def w_mma_bf16_f32 (tReg : Nat) (qA qB : Nat) (waitMask := 0#4) (bar : BitVec 2 := 1#2) : InstrWord :=
  { waitMask, depBar := bar, pred := Pred.uniform, opcode := Op.W_MMA_BF16_F32,
    dst := BitVec.ofNat 7 tReg, src0 := BitVec.ofNat 8 qA, src1 := BitVec.ofNat 8 qB }

def t_mov (vDst : Nat) (tReg : Nat) (row : Nat) (waitMask := 0#4) : InstrWord :=
  { waitMask, pred := Pred.exec, opcode := Op.T_MOV,
    dst := BitVec.ofNat 7 vDst, src0 := BitVec.ofNat 8 tReg, imm16 := BitVec.ofNat 16 row }

/-- Direct Core-to-Core Hardware Tile NoC Stream: streams 4×4 tile from `TMEM[tReg]`
    directly into destination core `dstCore`'s Tile Queue `dstQ` (0 DRAM bytes!). -/
def tile_send (dstCore dstQ tReg : Nat) (waitMask := 0x2#4) : InstrWord :=
  { waitMask, pred := Pred.uniform, opcode := Op.TILE_SEND,
    dst := BitVec.ofNat 7 dstQ, src0 := BitVec.ofNat 8 tReg, imm16 := BitVec.ofNat 16 dstCore }

/-- Assemble an array of `InstrWord`s into an array of 64-bit machine words (kernel-reducible!). -/
def assemble (prog : Array InstrWord) : Array (BitVec 64) :=
  (prog.toList.map encodeRaw).toArray

end LambdaGPU.Asm
