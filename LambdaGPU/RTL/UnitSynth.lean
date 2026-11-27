import Sparkle
import Sparkle.Compiler.Elab
import LambdaGPU.Smoke
import LambdaGPU.RTL.ALU
import LambdaGPU.RTL.BF16

namespace LambdaGPU.RTL.UnitSynth

open LambdaGPU.Smoke
open LambdaGPU.RTL
open LambdaGPU.RTL.BF16

#writeVerilogDesign macAcc "sim/smoke_mac.sv"
#writeVerilogDesign valuSig "sim/valu.sv"
#writeVerilogDesign saluSig "sim/salu.sv"
#writeVerilogDesign bf16MulSig "sim/bf16_mul.sv"

end LambdaGPU.RTL.UnitSynth
