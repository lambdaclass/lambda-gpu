#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo "  λ-GPU Bug-Injection Formal Proof Audit (5 Real GPU Bugs MUST Be Rejected)"
echo "========================================================================"

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

check_rejected() {
  local name="$1"
  local file="$2"
  if lake env lean "$file" >/dev/null 2>&1; then
    echo "[FAIL] $name was NOT rejected by Lean!"
    exit 1
  else
    echo "[PASS] Bug rejected at compile time: $name"
  fi
}

# Bug 1: Missing lane in EXEC divergence (drops bit 0 of else mask)
cat > "$TMPDIR/bug1.lean" << 'EOF'
import Std.Tactic.BVDecide
theorem buggy_divergence (e p : BitVec 32) :
    (e &&& p) ||| ((e &&& (~~~p)) &&& 0xFFFFFFFE#32) = e := by
  bv_decide
EOF
check_rejected "1. Lost lane in EXEC divergence" "$TMPDIR/bug1.lean"

# Bug 2: Starving fixed-priority scheduler (warp 3 starves when warp 0 stays ready)
cat > "$TMPDIR/bug2.lean" << 'EOF'
import Std.Tactic.BVDecide
def fixedGrant (ready : BitVec 4) : BitVec 2 :=
  if (ready &&& 1#4) != 0#4 then 0#2
  else if (ready &&& 2#4) != 0#4 then 1#2
  else if (ready &&& 4#4) != 0#4 then 2#2
  else 3#2
theorem buggy_sched_no_starve (w : BitVec 2) (m0 m1 m2 m3 : BitVec 4) :
    (m0 &&& (1#4 <<< (0#2 ++ w))) ≠ 0#4 →
    (m1 &&& (1#4 <<< (0#2 ++ w))) ≠ 0#4 →
    (m2 &&& (1#4 <<< (0#2 ++ w))) ≠ 0#4 →
    (m3 &&& (1#4 <<< (0#2 ++ w))) ≠ 0#4 →
    fixedGrant m0 = w ∨ fixedGrant m1 = w ∨ fixedGrant m2 = w ∨ fixedGrant m3 = w := by
  unfold fixedGrant; bv_decide
EOF
check_rejected "2. Starvation in fixed-priority warp scheduler" "$TMPDIR/bug2.lean"

# Bug 3: Unguarded T_MOV (waitMask = 0 instead of B1)
cat > "$TMPDIR/bug3.lean" << 'EOF'
import LambdaGPU.Compiler.TileDSL
open LambdaGPU.Asm LambdaGPU.Compiler
theorem buggy_unguarded_tmov :
    checkTMovBarriers #[t_mov 1 0 0 (waitMask := 0#4)] = true := by
  decide
EOF
check_rejected "3. Unguarded T_MOV async barrier race" "$TMPDIR/bug3.lean"

# Bug 4: Deadlock-prone Y->X routing turn in 2x2 Tile NoC
cat > "$TMPDIR/bug4.lean" << 'EOF'
import LambdaGPU.Proofs.NoCProofs
open LambdaGPU.Proofs
def buggyHop (cur dst : MeshCoord) : MeshCoord :=
  if cur.y != dst.y then { cur with y := dst.y }
  else { cur with x := !cur.x }
theorem buggy_noc_no_yx_turn (cur dst : MeshCoord) :
    cur.x = dst.x → (buggyHop cur dst).x = dst.x := by
  cases cur; cases dst; simp [buggyHop]; decide
EOF
check_rejected "4. Illegal Y->X turn in 2x2 Tile NoC" "$TMPDIR/bug4.lean"

# Bug 5: TQUEUE buffer overflow (push increments count past cap)
cat > "$TMPDIR/bug5.lean" << 'EOF'
import LambdaGPU.Proofs.SchedulerProofs
open LambdaGPU.Proofs
theorem buggy_tqueue_overflow (cap : Nat) (h : cap > 0) :
    ∀ cnt, cnt ≤ cap → cnt + 1 ≤ cap := by
  omega
EOF
check_rejected "5. TQUEUE capacity overflow on unguarded push" "$TMPDIR/bug5.lean"

echo ""
echo "ALL 5/5 INJECTED GPU BUGS REJECTED BY LEAN 4 KERNEL!"
