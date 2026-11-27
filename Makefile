.PHONY: all proofs gen firtool verilator verilator-direct audit bug-inject yosys clean

all: proofs gen firtool verilator audit bug-inject

proofs:
	lake build LambdaGPU

gen:
	lake build lambda-gpu-gen
	lake exe lambda-gpu-gen

firtool: gen
	firtool --format=fir --disable-all-randomization --strip-debug-info --verification-flavor=if-else-fatal gen/PipedTileCore.fir -o gen/PipedTileCore_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --verification-flavor=if-else-fatal gen/LambdaMesh2x2.fir -o gen/LambdaMesh2x2_firtool.sv
	firtool --format=fir --disable-all-randomization --strip-debug-info --verification-flavor=if-else-fatal gen/LambdaGPUCoreAXI4.fir -o gen/LambdaGPUCoreAXI4_firtool.sv
	@echo "=== Checking true hierarchy in gen/LambdaMesh2x2_firtool.sv & gen/LambdaGPUCoreAXI4_firtool.sv ==="
	@grep -nE "^module |PipedTileCore u_core" gen/LambdaMesh2x2_firtool.sv
	@grep -nE "^module |PipedTileCore u_core|SplitToAXI4Bridge u_axi4" gen/LambdaGPUCoreAXI4_firtool.sv

verilator: firtool
	verilator --cc --exe --build -j 0 --top-module PipedTileCore --prefix VPipedTileCore --Mdir sim/obj_v2_core gen/PipedTileCore_firtool.sv sim/tb_piped_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_core/VPipedTileCore
	verilator --cc --exe --build -j 0 --top-module LambdaMesh2x2 --prefix VLambdaMesh2x2 --Mdir sim/obj_v2_mesh gen/LambdaMesh2x2_firtool.sv sim/tb_mesh_noc.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_mesh/VLambdaMesh2x2
	verilator --cc --exe --build -j 0 --top-module LambdaGPUCoreAXI4 --prefix VLambdaGPUCoreAXI4 --Mdir sim/obj_v2_axi4 gen/LambdaGPUCoreAXI4_firtool.sv sim/tb_core_axi4.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC
	./sim/obj_v2_axi4/VLambdaGPUCoreAXI4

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
