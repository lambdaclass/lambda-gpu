.PHONY: all proofs synth golden cosim-core cosim-tile cosim-mesh audit yosys clean

all: proofs synth golden cosim-core cosim-tile cosim-mesh audit

proofs:
	lake build LambdaGPU

synth:
	lake build LambdaGPU.RTL.UnitSynth LambdaGPU.RTL.CoreSynth LambdaGPU.RTL.TileCoreSynth LambdaGPU.RTL.MeshSynth

golden:
	lake build lambda-gpu-smoke lambda-gpu-golden
	lake exe lambda-gpu-smoke
	lake exe lambda-gpu-golden

cosim-core:
	lake build lambda-gpu-cosim
	lake exe lambda-gpu-cosim
	verilator --cc --exe --build -j 0 --prefix VLambdaGPU_RTL_Core_lambdaCore --Mdir sim/obj_core sim/lambda_gpu_core.sv sim/tb_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT
	./sim/obj_core/VLambdaGPU_RTL_Core_lambdaCore

cosim-tile:
	lake build lambda-gpu-tile-cosim
	lake exe lambda-gpu-tile-cosim
	verilator --cc --exe --build -j 0 --prefix VLambdaGPU_RTL_TileCore_lambdaTileCore --Mdir sim/obj_tile sim/lambda_gpu_tile_core.sv sim/tb_tile_core.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT
	./sim/obj_tile/VLambdaGPU_RTL_TileCore_lambdaTileCore

cosim-mesh: cosim-tile
	verilator --cc --exe --build -j 0 --prefix VLambdaGPU_RTL_Mesh_lambdaMesh2x2 --Mdir sim/obj_mesh sim/lambda_gpu_mesh_2x2.sv sim/tb_mesh.cpp -Wno-WIDTH -Wno-UNUSED -Wno-UNOPTFLAT
	./sim/obj_mesh/VLambdaGPU_RTL_Mesh_lambdaMesh2x2

audit:
	lake env lean LambdaGPU/Proofs/Audit.lean

yosys:
	./scripts/yosys_ppa.sh

clean:
	rm -rf sim/obj_* sim/*.h
