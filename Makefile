.PHONY: all proofs gen firtool verilator verilator-direct cec bmc lec arcilator arcilator-bench audit bug-inject yosys pnr clean

all: proofs gen firtool verilator cec bmc lec arcilator audit bug-inject

proofs:
	lake build LambdaGPU

gen:
	lake build lambda-gpu-gen
	lake exe lambda-gpu-gen

firtool: gen
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables,disallowPackedArrays --verification-flavor=if-else-fatal gen/PipedTileCore.fir -o gen/PipedTileCore_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables,disallowPackedArrays --verification-flavor=if-else-fatal gen/LambdaMesh2x2.fir -o gen/LambdaMesh2x2_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables,disallowPackedArrays --verification-flavor=if-else-fatal gen/LambdaGPUCoreAXI4.fir -o gen/LambdaGPUCoreAXI4_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables,disallowPackedArrays --verification-flavor=if-else-fatal gen/LambdaMesh2x2SoC.fir -o gen/LambdaMesh2x2SoC_firtool.sv
	@set -e; for m in TileScoreboardCtrl SplitToAXI4Bridge AXI4Mux4 AXI4LiteCSR; do \
	  firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables,disallowPackedArrays --verification-flavor=if-else-fatal gen/$$m.fir -o gen/$${m}_firtool.sv; \
	done
	@echo "=== Checking true hierarchy in gen/LambdaMesh2x2SoC_firtool.sv ==="
	@grep -nE "^module |TileScoreboardCtrl u_sb|PipedTileCore u_core|SplitToAXI4Bridge u_axi|AXI4Mux4 u_mux4|AXI4LiteCSR u_csr" gen/LambdaMesh2x2SoC_firtool.sv

verilator: firtool
	verilator --cc --exe --build -j 0 --top-module PipedTileCore --prefix VPipedTileCore --Mdir sim/obj_v2_core gen/PipedTileCore_firtool.sv sim/tb_piped_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_core/VPipedTileCore
	verilator --cc --exe --build -j 0 --top-module LambdaMesh2x2 --prefix VLambdaMesh2x2 --Mdir sim/obj_v2_mesh gen/LambdaMesh2x2_firtool.sv sim/tb_mesh_noc.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_mesh/VLambdaMesh2x2
	verilator --cc --exe --build -j 0 --top-module LambdaGPUCoreAXI4 --prefix VLambdaGPUCoreAXI4 --Mdir sim/obj_v2_axi4 gen/LambdaGPUCoreAXI4_firtool.sv sim/tb_core_axi4.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_axi4/VLambdaGPUCoreAXI4
	verilator --cc --exe --build -j 0 --top-module LambdaMesh2x2SoC --prefix VLambdaMesh2x2SoC --Mdir sim/obj_v2_soc gen/LambdaMesh2x2SoC_firtool.sv sim/tb_mesh_soc.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_soc/VLambdaMesh2x2SoC

cec: gen
	@echo "=== Live Z3 CEC: Closing BF16, Softmax Transcendental & BF16->FP32 Wire-DAG <-> Spec Gap ==="
	@set -e; for f in CEC_BF16Mul_wire_vs_spec CEC_BF16Add_wire_vs_spec CEC_BF16MulToFp32_wire_vs_spec CEC_FP32Add_wire_vs_spec CEC_BF16Exp2_wire_vs_spec CEC_BF16Rcp_wire_vs_spec CEC_BF16MulFromProd_wire_vs_spec CEC_VALU_opt; do \
	  res=$$(z3 gen/$$f.smt2 | head -n 1); \
	  echo "  [POS] z3 gen/$$f.smt2 -> $$res"; \
	  if [ "$$res" != "unsat" ]; then echo "[FAIL] CEC $$f returned $$res (expected unsat)!"; exit 1; fi; \
	done
	@res=$$(z3 gen/Mutant_CEC_BF16Mul_bug.smt2 | head -n 1); \
	  echo "  [NEG] z3 gen/Mutant_CEC_BF16Mul_bug.smt2 -> $$res (mutant bug caught!)"; \
	  if [ "$$res" != "sat" ]; then echo "[FAIL] Mutant returned $$res (expected sat)!"; exit 1; fi
	@echo "=== ALL 8 GPU Z3 CEC PROOFS UNSAT + 1 NON-VACUITY MUTANT CAUGHT AS SAT! ==="

bmc: gen
	@echo "=== Live RTL-Level Z3 BMC (16 cyc) + Unbounded k-Induction on GPU TileScoreboardCtrl ==="
	@set -e; for f in TileScoreboardCtrl_bmc TileScoreboardCtrl_kind; do \
	  res=$$(z3 gen/$$f.smt2 | head -n 1); \
	  echo "  [POS] z3 gen/$$f.smt2 -> $$res"; \
	  if [ "$$res" != "unsat" ]; then echo "[FAIL] BMC/k-Ind $$f returned $$res (expected unsat)!"; exit 1; fi; \
	done
	@res=$$(z3 gen/Mutant_TileScoreboardCtrl_bug_bmc.smt2 | head -n 1); \
	  echo "  [NEG] z3 gen/Mutant_TileScoreboardCtrl_bug_bmc.smt2 -> $$res (overflow mutant caught!)"; \
	  if [ "$$res" != "sat" ]; then echo "[FAIL] Mutant returned $$res (expected sat)!"; exit 1; fi
	@echo "=== GPU RTL SCOREBOARD BMC + UNBOUNDED k-INDUCTION UNSAT + MUTANT CAUGHT AS SAT! ==="

lec: firtool
	@echo "=== GPU End-to-End Backend LEC (Yosys Pure I/O Miter SAT: Direct SV === CIRCT firtool SV!) ==="
	@set -e; for m in TileScoreboardCtrl SplitToAXI4Bridge AXI4Mux4 AXI4LiteCSR; do \
	  yosys -q -p "read_verilog -sv -DSYNTHESIS gen/$$m.sv; prep -top $$m; memory_map; flatten; rename $$m gold; design -stash gold; read_verilog -sv -DSYNTHESIS gen/$${m}_firtool.sv; prep -top $$m; memory_map; flatten; rename $$m gate; design -copy-from gold -as gold gold; miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter; hierarchy -top miter; sat -verify -prove-asserts -seq 8 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter"; \
	  echo "  [LEC PASS] Direct gen/$$m.sv === CIRCT gen/$${m}_firtool.sv (8-cycle pure I/O miter SAT!)"; \
	done
	@echo "=== Non-Vacuity GPU LEC Mutant Test (1-bit inverted output MUST fail sat -verify!) ==="
	@sed 's/assign q0_full_out = /assign q0_full_out = ~/' gen/TileScoreboardCtrl.sv > gen/TileScoreboardCtrl_mutant.sv
	@if yosys -q -p "read_verilog -sv -DSYNTHESIS gen/TileScoreboardCtrl_mutant.sv; prep -top TileScoreboardCtrl; memory_map; flatten; rename TileScoreboardCtrl gold; design -stash gold; read_verilog -sv -DSYNTHESIS gen/TileScoreboardCtrl_firtool.sv; prep -top TileScoreboardCtrl; memory_map; flatten; rename TileScoreboardCtrl gate; design -copy-from gold -as gold gold; miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter; hierarchy -top miter; sat -verify -prove-asserts -seq 8 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter" 2>/dev/null; then \
	  echo "[FAIL] Mutant GPU LEC unexpectedly passed!"; exit 1; \
	else \
	  echo "  [LEC NEG PASS] Mutant TileScoreboardCtrl_mutant.sv REJECTED by Yosys pure I/O miter SAT!"; \
	fi

arcilator: gen
	@echo "=== CIRCT arcilator LLVM IR Compilation & Native C++ Execution (Single Core + Full 4-Core SoC) ==="
	@set -e; for d in PipedTileCore LambdaMesh2x2SoC; do \
	  firtool --format=fir --ir-hw --disable-all-randomization gen/$$d.fir -o gen/$${d}_hw.mlir; \
	  arcilator gen/$${d}_hw.mlir --emit-llvm -o gen/$${d}_arc.ll; \
	  echo "  [ARC PASS] $$d -> FIRRTL -> HW MLIR -> arcilator LLVM IR ($$(wc -l < gen/$${d}_arc.ll) lines)"; \
	done
	arcilator gen/PipedTileCore_hw.mlir --state-file=gen/PipedTileCore_arc.json --no-runtime --emit-llvm -o gen/PipedTileCore_arc_bench.ll
	python3 scripts/gen_arc_header.py gen/PipedTileCore_arc.json gen/PipedTileCore_arc.h
	sed 's/nocreateundeforpoison //g' gen/PipedTileCore_arc_bench.ll > gen/PipedTileCore_arc_llvm21.ll
	clang++ -O3 -Wno-override-module gen/PipedTileCore_arc_llvm21.ll sim/tb_arcilator.cpp -o sim/obj_v2_arc_core
	./sim/obj_v2_arc_core

arcilator-bench: firtool arcilator
	verilator --cc --exe --build -j 0 -CFLAGS "-O3" --top-module PipedTileCore --prefix VPipedTileCore --Mdir sim/obj_v2_core_o3 gen/PipedTileCore_firtool.sv sim/tb_piped_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC >/dev/null
	@echo "=== Head-to-Head Simulator Throughput Benchmark (100x Full 20-Kernel Suite = 650,000 Cycles) ==="
	@./sim/obj_v2_core_o3/VPipedTileCore --bench 100 | grep VERILATOR
	@./sim/obj_v2_arc_core --bench 100

pnr: gen
	chmod +x scripts/pnr_ecp5.sh
	./scripts/pnr_ecp5.sh

verilator-direct: gen
	verilator --cc --exe --build -j 0 --top-module PipedTileCore --prefix VPipedTileCore --Mdir sim/obj_v2_direct_core gen/PipedTileCore.sv sim/tb_piped_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_direct_core/VPipedTileCore

audit: proofs
	lake env lean LambdaGPU/Proofs/Audit.lean

bug-inject: proofs
	./scripts/bug_injection_test.sh

yosys: gen
	./scripts/yosys_v2_ppa.sh

clean:
	rm -rf gen sim/obj_v2_*
