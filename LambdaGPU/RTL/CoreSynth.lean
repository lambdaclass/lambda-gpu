import Sparkle
import Sparkle.Compiler.Elab
import LambdaGPU.RTL.Core

set_option maxRecDepth 65536
set_option maxHeartbeats 64000000

namespace LambdaGPU.RTL.CoreSynth

open LambdaGPU.RTL.Core

#writeVerilogDesign lambdaCore "sim/lambda_gpu_core.sv"

end LambdaGPU.RTL.CoreSynth
