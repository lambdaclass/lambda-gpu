#include <iostream>
#include <iomanip>
#include <cstdint>
#include <vector>
#include "VLambdaGPU_RTL_Core_lambdaCore.h"
#include "verilated.h"
#include "cosim_tests.h"

static inline uint32_t getWord(const VlWide<6>& out, int wordIdxFromMSB) {
    // Sparkle bundleAll! [done, cycles, retired, pc0, gmemRdData, coalHits]
    // packs index 0 into the MSB [191:160] down to index 5 in LSB [31:0].
    return out[5 - wordIdxFromMSB];
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto tests = getCoSimTests();
    int passed = 0;

    std::cout << "\n=== λ-GPU 4-Lane × 4-Warp Core — Verilator 3-Way Co-Simulation ===\n";
    std::cout << std::left << std::setw(24) << "Kernel"
              << std::setw(7)  << "Warps"
              << std::setw(9)  << "Cycles"
              << std::setw(10) << "Retired"
              << std::setw(8)  << "CPI"
              << std::setw(10) << "CoalHits"
              << "Status\n";
    std::cout << std::string(78, '-') << "\n";

    for (const auto& t : tests) {
        auto* dut = new VLambdaGPU_RTL_Core_lambdaCore;
        auto tick = [&]() {
            dut->clk = 0; dut->eval();
            dut->clk = 1; dut->eval();
        };

        // Reset
        dut->rst = 1;
        dut->_gen_start = 0;
        dut->_gen_numWarpsCfg = t.numWarps;
        dut->_gen_imemWrEn = 0; dut->_gen_imemWrAddr = 0; dut->_gen_imemWrData = 0;
        dut->_gen_gmemWrEn = 0; dut->_gen_gmemWrAddr = 0; dut->_gen_gmemWrData = 0;
        dut->_gen_gmemRdAddr = 0;
        tick(); tick();
        dut->rst = 0;

        // Preload IMEM
        for (size_t i = 0; i < t.prog.size(); ++i) {
            dut->_gen_imemWrEn = 1;
            dut->_gen_imemWrAddr = static_cast<uint8_t>(i);
            dut->_gen_imemWrData = t.prog[i];
            tick();
        }
        dut->_gen_imemWrEn = 0;

        // Preload GMEM
        for (size_t i = 0; i < t.initGmem.size(); ++i) {
            dut->_gen_gmemWrEn = 1;
            dut->_gen_gmemWrAddr = static_cast<uint16_t>(i);
            dut->_gen_gmemWrData = t.initGmem[i];
            tick();
        }
        dut->_gen_gmemWrEn = 0;

        // Launch kernel
        dut->_gen_start = 1;
        tick();
        dut->_gen_start = 0;

        bool finished = false;
        int maxSim = 5000;
        for (int cyc = 0; cyc < maxSim; ++cyc) {
            tick();
            if (getWord(dut->out, 0) == 1) {
                finished = true;
                break;
            }
        }

        uint32_t cycles   = getWord(dut->out, 1);
        uint32_t retired  = getWord(dut->out, 2);
        uint32_t coalHits = getWord(dut->out, 5);

        if (!finished) {
            std::cerr << "[FAIL] " << t.name << " TIMEOUT! pc0=" << getWord(dut->out, 3)
                      << " cycles=" << cycles << "\n";
            delete dut;
            return 1;
        }

        // Verify all expected GMEM addresses against Lean Golden Model
        bool ok = true;
        for (const auto& [addr, exp] : t.expected) {
            dut->_gen_gmemRdAddr = addr;
            dut->eval();
            uint32_t got = getWord(dut->out, 4);
            if (got != exp) {
                std::cerr << "[FAIL] " << t.name << " GMEM[" << addr << "]: got "
                          << got << " (0x" << std::hex << got << std::dec
                          << "), expected " << exp << "\n";
                ok = false;
            }
        }

        double cpi = retired ? (double)cycles / (double)retired : 0.0;
        std::cout << std::left << std::setw(24) << t.name
                  << std::setw(7)  << t.numWarps
                  << std::setw(9)  << cycles
                  << std::setw(10) << retired
                  << std::setw(8)  << std::fixed << std::setprecision(2) << cpi
                  << std::setw(10) << coalHits
                  << (ok ? "PASS" : "FAIL") << "\n";

        delete dut;
        if (!ok) return 1;
        ++passed;
    }

    std::cout << "\nALL " << passed << "/" << tests.size()
              << " VERILATOR CO-SIMULATION KERNELS MATCH LEAN GOLDEN BIT-FOR-BIT!\n";
    return 0;
}
