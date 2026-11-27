#include <iostream>
#include <iomanip>
#include <cstdint>
#include <vector>
#include "VLambdaGPU_RTL_TileCore_lambdaTileCore.h"
#include "verilated.h"
#include "tile_cosim_tests.h"

static inline uint32_t getWord(const VlWide<8>& out, int idxFromMSB) {
    // TileCoreOut: [done, cycles, retired, pc0, gmemRdData, coalHits, mmaOps, dmaTiles]
    return out[7 - idxFromMSB];
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto tests = getTileCoSimTests();
    uint32_t valuMatMulCycles = 0;
    uint32_t wmmaMatMulCycles = 0;

    std::cout << "\n=== λ-GPU Phase 3 TileCore (TQUEUE + Async DMA + W_MMA + TMEM) — Verilator Co-Sim ===\n";
    std::cout << std::left << std::setw(24) << "Kernel"
              << std::setw(6)  << "Wrp"
              << std::setw(8)  << "Cycles"
              << std::setw(9)  << "Retired"
              << std::setw(8)  << "MMA_Ops"
              << std::setw(10) << "DMA_Tiles"
              << std::setw(10) << "MACs/Cyc"
              << "Status\n";
    std::cout << std::string(83, '-') << "\n";

    for (const auto& t : tests) {
        auto* dut = new VLambdaGPU_RTL_TileCore_lambdaTileCore;
        auto tick = [&]() {
            dut->clk = 0; dut->eval();
            dut->clk = 1; dut->eval();
        };

        dut->rst = 1;
        dut->_gen_start = 0;
        dut->_gen_numWarpsCfg = t.numWarps;
        dut->_gen_imemWrEn = 0; dut->_gen_imemWrAddr = 0; dut->_gen_imemWrData = 0;
        dut->_gen_gmemWrEn = 0; dut->_gen_gmemWrAddr = 0; dut->_gen_gmemWrData = 0;
        dut->_gen_gmemRdAddr = 0;
        tick(); tick();
        dut->rst = 0;

        for (size_t i = 0; i < t.prog.size(); ++i) {
            dut->_gen_imemWrEn = 1;
            dut->_gen_imemWrAddr = static_cast<uint8_t>(i);
            dut->_gen_imemWrData = t.prog[i];
            tick();
        }
        dut->_gen_imemWrEn = 0;

        for (size_t i = 0; i < t.initGmem.size(); ++i) {
            dut->_gen_gmemWrEn = 1;
            dut->_gen_gmemWrAddr = static_cast<uint16_t>(i);
            dut->_gen_gmemWrData = t.initGmem[i];
            tick();
        }
        dut->_gen_gmemWrEn = 0;

        dut->_gen_start = 1;
        tick();
        dut->_gen_start = 0;

        bool finished = false;
        for (int cyc = 0; cyc < 5000; ++cyc) {
            tick();
            if (getWord(dut->out, 0) == 1) {
                finished = true;
                break;
            }
        }

        uint32_t cycles   = getWord(dut->out, 1);
        uint32_t retired  = getWord(dut->out, 2);
        uint32_t mmaOps   = getWord(dut->out, 6);
        uint32_t dmaTiles = getWord(dut->out, 7);

        if (!finished) {
            std::cerr << "[FAIL] " << t.name << " TIMEOUT! pc0=" << getWord(dut->out, 3)
                      << " cycles=" << cycles << " retired=" << retired
                      << " dmaTiles=" << dmaTiles << " mmaOps=" << mmaOps << "\n";
            delete dut;
            return 1;
        }

        bool ok = true;
        for (const auto& [addr, exp] : t.expected) {
            dut->_gen_gmemRdAddr = addr;
            dut->eval();
            uint32_t got = getWord(dut->out, 4);
            if (got != exp) {
                std::cerr << "[FAIL] " << t.name << " GMEM[" << addr << "]: got "
                          << got << ", expected " << exp << "\n";
                ok = false;
            }
        }

        if (t.name == "matMul_4x4_valu") valuMatMulCycles = cycles;
        if (t.name == "tileGemm_4x4_wmma") wmmaMatMulCycles = cycles;

        double macsPerCyc = cycles ? (double)mmaOps / (double)cycles : 0.0;
        std::cout << std::left << std::setw(24) << t.name
                  << std::setw(6)  << t.numWarps
                  << std::setw(8)  << cycles
                  << std::setw(9)  << retired
                  << std::setw(8)  << mmaOps
                  << std::setw(10) << dmaTiles
                  << std::setw(10) << std::fixed << std::setprecision(2) << macsPerCyc
                  << (ok ? "PASS" : "FAIL") << "\n";

        delete dut;
        if (!ok) return 1;
    }

    if (valuMatMulCycles > 0 && wmmaMatMulCycles > 0) {
        double speedup = (double)valuMatMulCycles / (double)wmmaMatMulCycles;
        std::cout << "\n>>> ABLATION SPEEDUP (4x4 GEMM): VALU V_MAC = " << valuMatMulCycles
                  << " cyc vs. TileCore (TQUEUE+DMA+W_MMA+TMEM) = " << wmmaMatMulCycles
                  << " cyc => " << std::fixed << std::setprecision(2) << speedup << "x FASTER! <<<\n";
    }
    std::cout << "ALL " << tests.size() << "/" << tests.size()
              << " PHASE 3 TILECORE KERNELS PASSED BIT-FOR-BIT IN VERILATOR!\n";
    return 0;
}
