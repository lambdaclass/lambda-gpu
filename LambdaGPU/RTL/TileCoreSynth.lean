import Sparkle
import Sparkle.Compiler.Elab
import LambdaGPU.RTL.TileCore

set_option maxRecDepth 65536
set_option maxHeartbeats 64000000

namespace LambdaGPU.RTL.TileCoreSynth

open LambdaGPU.RTL.TileCore

#writeVerilogDesign lambdaTileCore "sim/lambda_gpu_tile_core.sv"

end LambdaGPU.RTL.TileCoreSynth
