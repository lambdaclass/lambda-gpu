import Sparkle
import Sparkle.Compiler.Elab
import LambdaGPU.RTL.Mesh

set_option maxRecDepth 65536
set_option maxHeartbeats 128000000

namespace LambdaGPU.RTL.MeshSynth

open LambdaGPU.RTL.Mesh

#writeVerilogDesign lambdaMesh2x2 "sim/lambda_gpu_mesh_2x2.sv"

end LambdaGPU.RTL.MeshSynth
