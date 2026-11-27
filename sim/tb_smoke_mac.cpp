#include <iostream>
#include <cstdint>
#include "VLambdaGPU_Smoke_macAcc.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new VLambdaGPU_Smoke_macAcc;
    dut->rst = 1; dut->clk = 0; dut->_gen_en = 0; dut->_gen_a = 0; dut->_gen_b = 0;
    dut->eval();
    dut->clk = 1; dut->eval();
    dut->clk = 0; dut->rst = 0; dut->eval();

    for (int t = 1; t <= 4; ++t) {
        dut->_gen_en = 1;
        dut->_gen_a = t;
        dut->_gen_b = 3;
        dut->clk = 1; dut->eval();
        dut->clk = 0; dut->eval();
    }
    dut->_gen_en = 0;
    dut->clk = 1; dut->eval();
    uint32_t out = dut->out;
    delete dut;
    if (out != 30) {
        std::cerr << "FAIL: Verilator macAcc expected 30, got " << out << "\n";
        return 1;
    }
    std::cout << "[PASS] Verilator smoke_mac.sv: acc = " << out << " (matches Lean JIT!)\n";
    return 0;
}
