.PHONY: all proofs gen firtool verilator verilator-direct cec arcilator audit bug-inject yosys pnr clean

all: proofs gen firtool verilator cec arcilator audit bug-inject

proofs:
	lake build LambdaGPU

gen:
	lake build lambda-gpu-gen
	lake exe lambda-gpu-gen

firtool: gen
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables --verification-flavor=if-else-fatal gen/PipedTileCore.fir -o gen/PipedTileCore_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables --verification-flavor=if-else-fatal gen/LambdaMesh2x2.fir -o gen/LambdaMesh2x2_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables --verification-flavor=if-else-fatal gen/LambdaGPUCoreAXI4.fir -o gen/LambdaGPUCoreAXI4_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --lowering-options=disallowLocalVariables --verification-flavor=if-else-fatal gen/LambdaMesh2x2SoC.fir -o gen/LambdaMesh2x2SoC_firtool.sv
	@echo "=== Checking true hierarchy in gen/LambdaMesh2x2SoC_firtool.sv ==="
	@grep -nE "^module |PipedTileCore u_core|SplitToAXI4Bridge u_axi|AXI4Mux4 u_mux4|AXI4LiteCSR u_csr" gen/LambdaMesh2x2SoC_firtool.sv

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

arcilator: gen
	@echo "=== CIRCT arcilator LLVM IR Compilation (Single Core + Full 4-Core SoC) ==="
	@set -e; for d in PipedTileCore LambdaMesh2x2SoC; do \
	  firtool --format=fir --ir-hw --disable-all-randomization gen/$$d.fir -o gen/$${d}_hw.mlir; \
	  arcilator gen/$${d}_hw.mlir --emit-llvm -o gen/$${d}_arc.ll; \
	  echo "  [ARC PASS] $$d -> FIRRTL -> HW MLIR -> arcilator LLVM IR ($$(wc -l < gen/$${d}_arc.ll) lines)"; \
	done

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
