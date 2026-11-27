import LambdaGPU.Config
import LambdaGPU.Spec.ISA
import LambdaGPU.HDL.BF16

/-!
# Pure Golden Functional Simulator for λISA-64 (`LambdaGPU.Spec.Golden`)

Serves as the mathematical reference semantics for λ-GPU across all phases.
Both `lambda-hdl` FIRRTL/CIRCT `firtool` and direct SystemVerilog co-simulation must match
this golden model bit-for-bit.
-/

namespace LambdaGPU.Golden

open LambdaGPU.ISA

/-- Per-warp architectural state in the golden model. -/
structure WarpState where
  pc      : Nat := 0
  halted  : Bool := false
  atBar   : Bool := false
  sgpr    : Array (BitVec 32)  -- 64 scalar registers (s0=0, s1=EXEC)
  vgpr    : Array (Array (BitVec 32)) -- [lane][reg]
  p1      : BitVec 32 := 0#32
  p2      : BitVec 32 := 0#32
  p3      : BitVec 32 := 0#32
  deriving Repr, Inhabited

/-- Per-core architectural state in the golden model. -/
structure CoreState where
  cfg     : GPUConfig
  warps   : Array WarpState
  imem    : Array (BitVec 64)
  gmem    : Array (BitVec 32)
  smem    : Array (BitVec 32)
  tmem    : Array (Array (BitVec 32)) -- [tReg][elem] (tileDim * tileDim)
  tqueues : Array (Array (Array (BitVec 32))) -- [qIdx][slot][tile words]
  cycles  : Nat := 0
  deriving Repr

def allLanesMask (n : Nat) : BitVec 32 :=
  BitVec.ofNat 32 ((1 <<< n) - 1)

def initWarp (cfg : GPUConfig) (warpId blockId coreId : Nat) : WarpState :=
  let s0 := Array.replicate 64 0#32
    |>.set! SReg.exec (allLanesMask cfg.numLanes)
    |>.set! SReg.warpId (BitVec.ofNat 32 warpId)
    |>.set! SReg.blockId (BitVec.ofNat 32 blockId)
    |>.set! SReg.blockDim (BitVec.ofNat 32 (cfg.numWarps * cfg.numLanes))
    |>.set! SReg.gridDim (BitVec.ofNat 32 cfg.numCores)
    |>.set! SReg.coreId (BitVec.ofNat 32 coreId)
  let v0 := Array.replicate cfg.numLanes (Array.replicate 128 0#32)
  { sgpr := s0, vgpr := v0 }

def initCore (cfg : GPUConfig) (imem : Array (BitVec 64)) (gmem : Array (BitVec 32))
    (coreId : Nat := 0) (blockId : Nat := 0) : CoreState :=
  let warps := Array.ofFn (n := cfg.numWarps) fun ⟨w, _⟩ => initWarp cfg w blockId coreId
  let gmemPadded :=
    if gmem.size >= cfg.gmemWords then gmem
    else gmem ++ Array.replicate (cfg.gmemWords - gmem.size) 0#32
  let smem := Array.replicate cfg.smemWords 0#32
  let tmem := Array.replicate 4 (Array.replicate (cfg.tileDim * cfg.tileDim) 0#32)
  let tqueues := Array.replicate cfg.numTileQueues #[]
  { cfg, warps, imem, gmem := gmemPadded, smem, tmem, tqueues }

def readSgpr (w : WarpState) (cycles : Nat) (idx : Nat) : BitVec 32 :=
  if idx == SReg.zero then 0#32
  else if idx == SReg.cycle then BitVec.ofNat 32 cycles
  else w.sgpr.getD idx 0#32

def writeSgpr (w : WarpState) (idx : Nat) (val : BitVec 32) : WarpState :=
  if idx == SReg.zero || idx >= 64 then w
  else { w with sgpr := w.sgpr.set! idx val }

def readVgpr (w : WarpState) (lane idx : Nat) : BitVec 32 :=
  (w.vgpr.getD lane #[]).getD idx 0#32

def writeVgpr (w : WarpState) (lane idx : Nat) (val : BitVec 32) : WarpState :=
  if lane >= w.vgpr.size || idx >= 128 then w
  else
    let row := w.vgpr[lane]!.set! idx val
    { w with vgpr := w.vgpr.set! lane row }

def readOpnd (w : WarpState) (cycles : Nat) (lane : Nat) (opnd : BitVec 8) : BitVec 32 :=
  if Opnd.isVgpr opnd then readVgpr w lane opnd.toNat
  else if Opnd.isSgpr opnd then readSgpr w cycles (opnd.toNat - 128)
  else Opnd.evalInlineConst opnd (BitVec.ofNat 32 lane)

def readScalarOpnd (w : WarpState) (cycles : Nat) (opnd : BitVec 8) : BitVec 32 :=
  if Opnd.isSgpr opnd then readSgpr w cycles (opnd.toNat - 128)
  else if Opnd.isConst opnd then Opnd.evalInlineConst opnd 0#32
  else readVgpr w 0 opnd.toNat

def laneActive (mask : BitVec 32) (lane : Nat) : Bool :=
  ((mask.toNat >>> lane) &&& 1) == 1

/-- Execute one instruction for warp `wid` on `st`. -/
def stepWarp (st : CoreState) (wid : Nat) : CoreState :=
  if wid >= st.warps.size then st else
  let w := st.warps[wid]!
  if w.halted || w.atBar then st else
  let raw := st.imem.getD w.pc 0#64
  let ins := decodeRaw raw
  let op  := ins.opcode
  let exec := readSgpr w st.cycles SReg.exec
  let allL := allLanesMask st.cfg.numLanes
  let active := computeActiveMask exec w.p1 w.p2 w.p3 ins.pred allL
  let dstIdx := ins.dst.toNat
  let nextPc := w.pc + 1
  -- Scalar & Control
  if op == Op.NOP then
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_END then
    let w' := { w with halted := true }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_BAR then
    let w' := { w with pc := nextPc, atBar := true }
    let warps1 := st.warps.set! wid w'
    -- Release barrier if all non-halted warps reached S_BAR
    let allAtBar := warps1.toList.all fun wr => wr.halted || wr.atBar
    let warps2 := if allAtBar then (warps1.toList.map (fun wr => { wr with atBar := false })).toArray else warps1
    { st with warps := warps2, cycles := st.cycles + 1 }
  else if op == Op.S_MOVI then
    let w' := writeSgpr { w with pc := nextPc } dstIdx ins.imm32
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_JMP then
    let w' := { w with pc := ins.imm16.toNat }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_BR_Z then
    let cond := readScalarOpnd w st.cycles ins.src0
    let pc' := if cond == 0#32 then ins.imm16.toNat else nextPc
    let w' := { w with pc := pc' }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_BR_NZ then
    let cond := readScalarOpnd w st.cycles ins.src0
    let pc' := if cond != 0#32 then ins.imm16.toNat else nextPc
    let w' := { w with pc := pc' }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_BR_EXECZ then
    let pc' := if (exec &&& allL) == 0#32 then ins.imm16.toNat else nextPc
    let w' := { w with pc := pc' }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_AND_SAVEEXEC then
    let m := readScalarOpnd w st.cycles ins.src0
    let w1 := writeSgpr { w with pc := nextPc } dstIdx exec
    let w2 := writeSgpr w1 SReg.exec (exec &&& m &&& allL)
    { st with warps := st.warps.set! wid w2, cycles := st.cycles + 1 }
  else if op == Op.S_OR_EXEC then
    let m := readScalarOpnd w st.cycles ins.src0
    let w' := writeSgpr { w with pc := nextPc } SReg.exec ((exec ||| m) &&& allL)
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op == Op.S_XOR_EXEC then
    let m := readScalarOpnd w st.cycles ins.src0
    let w' := writeSgpr { w with pc := nextPc } SReg.exec ((exec ^^^ m) &&& allL)
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else if op.toNat >= 0x01 && op.toNat <= 0x0C then
    let a := readScalarOpnd w st.cycles ins.src0
    let b := readScalarOpnd w st.cycles ins.src1
    let res := saluSpec op a b
    let w' := writeSgpr { w with pc := nextPc } dstIdx res
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Vector MOVI
  else if op == Op.V_MOVI then
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then writeVgpr acc lane dstIdx ins.imm32 else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Vector CMP (writes P1/P2/P3)
  else if op == Op.V_CMP_EQ || op == Op.V_CMP_LT || op == Op.V_CMP_ULT then
    let maskVal : BitVec 32 := (List.range st.cfg.numLanes).foldl (fun m lane =>
      let a := readOpnd w st.cycles lane ins.src0
      let b := readOpnd w st.cycles lane ins.src1
      let bit :=
        if op == Op.V_CMP_EQ then a == b
        else if op == Op.V_CMP_LT then BitVec.slt a b
        else BitVec.ult a b
      if bit && laneActive active lane then m ||| (1#32 <<< lane) else m
    ) 0#32
    let pSel := dstIdx % 4
    let w' :=
      if pSel == 1 then { w with pc := nextPc, p1 := maskVal }
      else if pSel == 2 then { w with pc := nextPc, p2 := maskVal }
      else if pSel == 3 then { w with pc := nextPc, p3 := maskVal }
      else { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Warp Shuffle (V_SHFL)
  else if op == Op.V_SHFL then
    let mode := ins.imm16.toNat % 4
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then
        let arg := (readOpnd w st.cycles lane ins.src1).toNat
        let srcLane :=
          if mode == 0 then (lane ^^^ arg) % st.cfg.numLanes
          else if mode == 1 then (lane + arg) % st.cfg.numLanes
          else if mode == 2 then (lane + st.cfg.numLanes - (arg % st.cfg.numLanes)) % st.cfg.numLanes
          else arg % st.cfg.numLanes
        let val := readOpnd w st.cycles srcLane ins.src0
        writeVgpr acc lane dstIdx val
      else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Vector ALU (0x20..0x2F, plus BF16 vector epilogue ops 0x35..0x36)
  else if (op.toNat >= 0x20 && op.toNat <= 0x2F) || op == Op.V_BF16_RELU || op == Op.V_BF16_MAX then
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then
        let a := readOpnd w st.cycles lane ins.src0
        let b := readOpnd w st.cycles lane ins.src1
        let c := readOpnd w st.cycles lane ins.src2
        writeVgpr acc lane dstIdx (valuSpec op a b c)
      else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Global Load (LDG)
  else if op == Op.LDG then
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then
        let addr := (readOpnd w st.cycles lane ins.src0 + readOpnd w st.cycles lane ins.src1 + ins.simm16).toNat
        let val := st.gmem.getD addr 0#32
        writeVgpr acc lane dstIdx val
      else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Global Store (STG)
  else if op == Op.STG then
    let gmem' := (List.range st.cfg.numLanes).foldl (fun mem lane =>
      if laneActive active lane then
        let addr := (readOpnd w st.cycles lane ins.src0 + readOpnd w st.cycles lane ins.src1 + ins.simm16).toNat
        let val  := readOpnd w st.cycles lane ins.src2
        if addr < mem.size then mem.set! addr val else mem
      else mem
    ) st.gmem
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', gmem := gmem', cycles := st.cycles + 1 }
  -- Shared Load (LDS)
  else if op == Op.LDS then
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then
        let addr := (readOpnd w st.cycles lane ins.src0 + readOpnd w st.cycles lane ins.src1 + ins.simm16).toNat
        let val := st.smem.getD addr 0#32
        writeVgpr acc lane dstIdx val
      else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  -- Shared Store (STS)
  else if op == Op.STS then
    let smem' := (List.range st.cfg.numLanes).foldl (fun mem lane =>
      if laneActive active lane then
        let addr := (readOpnd w st.cycles lane ins.src0 + readOpnd w st.cycles lane ins.src1 + ins.simm16).toNat
        let val  := readOpnd w st.cycles lane ins.src2
        if addr < mem.size then mem.set! addr val else mem
      else mem
    ) st.smem
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', smem := smem', cycles := st.cycles + 1 }
  -- Tile Queue DMA_PUSH (reads tileDim*tileDim words from GMEM into TQUEUE[dst])
  else if op == Op.DMA_PUSH then
    let qIdx := dstIdx % st.cfg.numTileQueues
    let base := (readScalarOpnd w st.cycles ins.src0).toNat
    let nWords := st.cfg.tileDim * st.cfg.tileDim
    let stride := if ins.imm16.toNat == 0 then st.cfg.tileDim else ins.imm16.toNat
    let tile := Array.ofFn (n := nWords) fun ⟨i, _⟩ =>
      let r := i / st.cfg.tileDim
      let c := i % st.cfg.tileDim
      st.gmem.getD (base + r * stride + c) 0#32
    let q' := (st.tqueues.getD qIdx #[]).push tile
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', tqueues := st.tqueues.set! qIdx q', cycles := st.cycles + 1 }
  -- T_CLEAR (zero TMEM[dst])
  else if op == Op.T_CLEAR then
    let tIdx := dstIdx % 4
    let zeros := Array.replicate (st.cfg.tileDim * st.cfg.tileDim) 0#32
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', tmem := st.tmem.set! tIdx zeros, cycles := st.cycles + 1 }
  -- W_MMA_I8 (pop A from Q[src0], B from Q[src1], matmul-accumulate into TMEM[dst])
  else if op == Op.W_MMA_I8 then
    let qA := ins.src0.toNat % st.cfg.numTileQueues
    let qB := ins.src1.toNat % st.cfg.numTileQueues
    let qaArr := st.tqueues.getD qA #[]
    let qbArr := st.tqueues.getD qB #[]
    if qaArr.isEmpty || qbArr.isEmpty then
      -- Backpressure stall until both tiles arrive
      { st with cycles := st.cycles + 1 }
    else
      let tileA := qaArr[0]!
      let tileB := qbArr[0]!
      let tqs1 := st.tqueues.set! qA (qaArr.toList.drop 1).toArray
      let tqs2 := tqs1.set! qB (qbArr.toList.drop 1).toArray
      let tIdx := dstIdx % 4
      let d := st.cfg.tileDim
      let accTile := st.tmem.getD tIdx (Array.replicate (d * d) 0#32)
      let newTile := Array.ofFn (n := d * d) fun ⟨idx, _⟩ =>
        let r := idx / d
        let c := idx % d
        (List.range d).foldl (fun sum k =>
          sum + tileA.getD (r * d + k) 0#32 * tileB.getD (k * d + c) 0#32
        ) (accTile.getD idx 0#32)
      let w' := { w with pc := nextPc }
      { st with warps := st.warps.set! wid w', tqueues := tqs2, tmem := st.tmem.set! tIdx newTile, cycles := st.cycles + 1 }
  -- W_MMA_BF16 (pop A from Q[src0], B from Q[src1], BF16 matmul-accumulate into TMEM[dst] low 16 bits)
  else if op == Op.W_MMA_BF16 then
    let qA := ins.src0.toNat % st.cfg.numTileQueues
    let qB := ins.src1.toNat % st.cfg.numTileQueues
    let qaArr := st.tqueues.getD qA #[]
    let qbArr := st.tqueues.getD qB #[]
    if qaArr.isEmpty || qbArr.isEmpty then
      { st with cycles := st.cycles + 1 }
    else
      let tileA := qaArr[0]!
      let tileB := qbArr[0]!
      let tqs1 := st.tqueues.set! qA (qaArr.toList.drop 1).toArray
      let tqs2 := tqs1.set! qB (qbArr.toList.drop 1).toArray
      let tIdx := dstIdx % 4
      let d := st.cfg.tileDim
      let accTile := st.tmem.getD tIdx (Array.replicate (d * d) 0#32)
      let newTile := Array.ofFn (n := d * d) fun ⟨idx, _⟩ =>
        let r := idx / d
        let c := idx % d
        let res16 := (List.range d).foldl (fun sum16 k =>
          let a16 := BitVec.extractLsb' 0 16 (tileA.getD (r * d + k) 0#32)
          let b16 := BitVec.extractLsb' 0 16 (tileB.getD (k * d + c) 0#32)
          LambdaGPU.HDL.BF16.bf16MacSpec a16 b16 sum16
        ) (BitVec.extractLsb' 0 16 (accTile.getD idx 0#32))
        BitVec.zeroExtend 32 res16
      let w' := { w with pc := nextPc }
      { st with warps := st.warps.set! wid w', tqueues := tqs2, tmem := st.tmem.set! tIdx newTile, cycles := st.cycles + 1 }
  -- W_MMA_BF16_F32 (mixed-precision BF16 × BF16 + FP32 -> FP32 accumulate into full 32-bit TMEM[dst])
  else if op == Op.W_MMA_BF16_F32 then
    let qA := ins.src0.toNat % st.cfg.numTileQueues
    let qB := ins.src1.toNat % st.cfg.numTileQueues
    let qaArr := st.tqueues.getD qA #[]
    let qbArr := st.tqueues.getD qB #[]
    if qaArr.isEmpty || qbArr.isEmpty then
      { st with cycles := st.cycles + 1 }
    else
      let tileA := qaArr[0]!
      let tileB := qbArr[0]!
      let tqs1 := st.tqueues.set! qA (qaArr.toList.drop 1).toArray
      let tqs2 := tqs1.set! qB (qbArr.toList.drop 1).toArray
      let tIdx := dstIdx % 4
      let d := st.cfg.tileDim
      let accTile := st.tmem.getD tIdx (Array.replicate (d * d) 0#32)
      let newTile := Array.ofFn (n := d * d) fun ⟨idx, _⟩ =>
        let r := idx / d
        let c := idx % d
        (List.range d).foldl (fun sum32 k =>
          let a16 := BitVec.extractLsb' 0 16 (tileA.getD (r * d + k) 0#32)
          let b16 := BitVec.extractLsb' 0 16 (tileB.getD (k * d + c) 0#32)
          LambdaGPU.HDL.BF16.bf16F32MacSpec a16 b16 sum32
        ) (accTile.getD idx 0#32)
      let w' := { w with pc := nextPc }
      { st with warps := st.warps.set! wid w', tqueues := tqs2, tmem := st.tmem.set! tIdx newTile, cycles := st.cycles + 1 }
  -- T_MOV (drain row `imm16` of TMEM[src0] into VGPR[dst] across lanes)
  else if op == Op.T_MOV then
    let tIdx := ins.src0.toNat % 4
    let row  := ins.imm16.toNat % st.cfg.tileDim
    let tile := st.tmem.getD tIdx #[]
    let w' := (List.range st.cfg.numLanes).foldl (fun acc lane =>
      if laneActive active lane then
        let val := tile.getD (row * st.cfg.tileDim + lane) 0#32
        writeVgpr acc lane dstIdx val
      else acc
    ) { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }
  else
    let w' := { w with pc := nextPc }
    { st with warps := st.warps.set! wid w', cycles := st.cycles + 1 }

/-- Run all warps round-robin until all warps halt or `maxCycles` is reached. -/
def runCore (st : CoreState) (maxCycles : Nat := 10000) : CoreState :=
  let rec go (fuel : Nat) (rr : Nat) (cur : CoreState) : CoreState :=
    match fuel with
    | 0 => cur
    | n + 1 =>
      if cur.warps.toList.all (·.halted) then cur
      else
        let nW := cur.warps.size
        -- Pick next ready warp starting from `rr`
        let found := (List.range nW).find? fun off =>
          let w := cur.warps[(rr + off) % nW]!
          !w.halted && !w.atBar
        match found with
        | none => cur
        | some off =>
          let wid := (rr + off) % nW
          let cur' := stepWarp cur wid
          go n ((wid + 1) % nW) cur'
  go maxCycles 0 st

end LambdaGPU.Golden
