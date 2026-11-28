import LambdaHDL.Core.Refinement
import LambdaGPU.HDL.PipedTileCore
import LambdaGPU.Proofs.CompilerProofs

namespace LambdaGPU.Examples.GemmRefinement

open LambdaHDL LambdaGPU.Golden LambdaGPU.HDL LambdaGPU.Proofs

abbrev Word := BitVec 32
abbrev Write := Nat × Word

private def program := LambdaGPU.Asm.assemble (LambdaGPU.Compiler.compileGemm4x4 0 16 32)

private def goldenConfig : GPUConfig :=
  { numWarps := 1, numLanes := 4, tileDim := 4, numTileQueues := 2, gmemWords := 64, smemWords := 64 }

def mathWrites (a b : Fin 16 → Word) : List Write :=
  (List.finRange 16).map fun i => (32 + i.val, matMul4x4Entry a b (i.val / 4) (i.val % 4))

def goldenWrites (initial : Array Word) : List Write :=
  let final := stepN 16 (initCore goldenConfig program initial)
  (List.finRange 16).map fun i => (32 + i.val, final.gmem.getD (32 + i.val) 0#32)

theorem goldenWrites_eq_math (a b : Fin 16 → Word) (initial : Array Word)
    (size : initial.size = 64) (ha : ∀ i : Fin 16, initial.getD i.val 0#32 = a i)
    (hb : ∀ i : Fin 16, initial.getD (16 + i.val) 0#32 = b i) :
    goldenWrites initial = mathWrites a b := by
  unfold goldenWrites mathWrites
  apply List.map_congr_left
  intro i _
  have h := (compileGemm4x4_end_to_end_spec a b initial size ha hb).2.2
    ⟨i.val / 4, by omega⟩ ⟨i.val % 4, by omega⟩
  have addr : 32 + (i.val / 4) * 4 + i.val % 4 = 32 + i.val := by omega
  rw [addr] at h
  exact congrArg (fun word => (32 + i.val, word)) h

private structure Reply where
  due : Nat
  tag : BitVec 8
  address : Nat

private structure Driver where
  core : ModState
  memory : Array Word
  replies : List Reply := []
  readCount : Nat := 0
  cycle : Nat := 0
  done : Bool := false

private def coreInputs : HEnv :=
  HEnv.empty |>.setBV "warp_enable_mask" 1#4 |>.setBV "grid_dim" 1#4
    |>.setBit "noc_tx_ready" true

private def coreModule : HModule := pipedTileCore

private def stepCore (state : ModState) (inputs : HEnv) : ModState × HEnv :=
  let (next, outputs) := stepDesign pipedTileCoreDesign state inputs
  (Refinement.cacheMemories coreModule next, outputs)

theorem stepCore_eq (state : ModState) (inputs : HEnv) :
    stepCore state inputs = stepDesign pipedTileCoreDesign state inputs := by
  cases h : stepDesign pipedTileCoreDesign state inputs
  simp [stepCore, h, Refinement.cacheMemories_eq]

private def preload (initial : Array Word) : Driver := Id.run do
  let mut state := initDesignState pipedTileCoreDesign
  for (word, index) in program.toList.zipIdx do
    let inputs := coreInputs |>.setBit "imem_we" true
      |>.setBV "imem_waddr" (BitVec.ofNat 8 index) |>.setBV "imem_wdata" word
    state := (stepCore state inputs).1
  let start := coreInputs.setBit "start_run" true
  return { core := (stepCore state start).1, memory := initial }

private def tick (delay : Nat → Nat) (requestReady : Nat → Bool) :
    Refinement.Step Driver Unit Write := fun driver _ => Id.run do
  if driver.done then
    return (driver, [])
  let ready := requestReady driver.cycle
  let mut inputs := coreInputs.setBit "ext_req_ready" ready
  let mut replies := driver.replies
  if let reply :: rest := replies then
    if reply.due <= driver.cycle then
      replies := rest
      inputs := inputs |>.setBit "ext_resp_valid" true |>.setBV "ext_resp_tag" reply.tag
      for lane in [0:4] do
        inputs := inputs.setBV s!"ext_resp_d{lane}" (driver.memory.getD (reply.address + lane) 0#32)
  let (core, out) := stepCore driver.core inputs
  let mut memory := driver.memory
  let mut reads := driver.readCount
  let mut writes : List Write := []
  if ready && out.lookup .bit "ext_req_valid" then
    let address := (out.lookup (.bv 16) "ext_req_addr").toNat
    if out.lookup .bit "ext_req_we" then
      let mask := out.lookup (.bv 4) "ext_req_wmask"
      for lane in [0:4] do
        if mask.getLsbD lane then
          let word := out.lookup (.bv 32) s!"ext_req_wdata{lane}"
          memory := memory.setIfInBounds (address + lane) word
          writes := (address + lane, word) :: writes
    else
      let burst := out.lookup .bit "ext_req_burst"
      let tag := out.lookup (.bv 8) "ext_req_tag"
      let due := driver.cycle + max 1 (delay reads)
      let newReplies := (List.range (if burst then 4 else 1)).map fun beat =>
        let beatTag := if burst then (tag &&& 0xF3#8) ||| BitVec.ofNat 8 (beat * 4) else tag
        { due := due + beat, tag := beatTag, address := address + beat * 4 : Reply }
      replies := replies ++ newReplies
      reads := reads + 1
  let done := out.lookup .bit "done" && replies.isEmpty
  return ({ core, memory, replies, readCount := reads, cycle := driver.cycle + 1, done }, writes.reverse)

structure Execution where
  completed : Bool
  cycles : Nat
  readCount : Nat
  writes : List Write

/-- Run the HDL with in-order memory service and per-transaction delays. -/
def execute (initial : Array Word) (delay : Nat → Nat) (requestReady : Nat → Bool)
    (fuel : Nat) : Execution :=
  let (driver, writes) := Refinement.run (tick delay requestReady) (preload initial) (List.replicate fuel ())
  { completed := driver.done, cycles := driver.cycle, readCount := driver.readCount, writes }

def matchesISA (initial : Array Word) (run : Execution) : Bool :=
  run.completed && run.readCount == 2 && run.writes == goldenWrites initial

/-- A successful executable comparison certifies the ordered mathematical writes for
    the supplied run. The comparison is parameterized by the entire memory schedule. -/
theorem writes_of_matchesISA (initial : Array Word) (delay : Nat → Nat) (requestReady : Nat → Bool)
    (fuel : Nat) (a b : Fin 16 → Word)
    (size : initial.size = 64) (ha : ∀ i : Fin 16, initial.getD i.val 0#32 = a i)
    (hb : ∀ i : Fin 16, initial.getD (16 + i.val) 0#32 = b i)
    (tested : matchesISA initial (execute initial delay requestReady fuel) = true) :
    let run := execute initial delay requestReady fuel
    run.completed = true ∧ run.writes = mathWrites a b := by
  simp only [matchesISA, Bool.and_eq_true, beq_iff_eq] at tested
  exact ⟨tested.1.1, tested.2.trans (goldenWrites_eq_math a b initial size ha hb)⟩

def check (initial : Array Word) (delay : Nat → Nat) (requestReady : Nat → Bool)
    (fuel : Nat := 500) : Except String Nat := do
  if initial.size != 64 then
    throw "GEMM requires a 64-word backing memory"
  let run := execute initial delay requestReady fuel
  if matchesISA initial run then
    return run.cycles
  if !run.completed then
    throw s!"GEMM did not complete after {fuel} cycles"
  if run.readCount != 2 then
    throw s!"Expected two DMA read requests, saw {run.readCount}"
  throw s!"GEMM write trace differs from the ISA\nactual {repr run.writes}\nexpected {repr (goldenWrites initial)}"

private def data (salt : Nat) : Array Word :=
  (Array.range 64).map fun i =>
    if i < 32 then BitVec.ofInt 32 (((i * (salt + 3) + (i / 3) * 7) % 33 : Nat) - (16 : Int))
    else 0#32

def run : IO Unit := do
  let latencies := [1, 3, 17, 50]
  for salt in [1, 7] do
    for first in latencies do
      for second in latencies do
        let delay (request : Nat) := if request == 0 then first else second
        let ready (cycle : Nat) := cycle % 7 ≥ 2
        match check (data salt) delay ready with
        | .ok _ => pure ()
        | .error err =>
          throw (IO.userError s!"GEMM data seed {salt}, DMA latencies ({first}, {second}): {err}")
  IO.println "PipedTileCore GEMM matched all 16 ordered writes in each of 32 runs"

end LambdaGPU.Examples.GemmRefinement

def main : IO Unit := LambdaGPU.Examples.GemmRefinement.run
