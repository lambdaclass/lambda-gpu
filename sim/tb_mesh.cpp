#include <iostream>
#include <iomanip>
#include <cstdint>
#include <vector>
#include "VLambdaGPU_RTL_Mesh_lambdaMesh2x2.h"
#include "verilated.h"
#include "tile_cosim_tests.h"

static inline uint32_t getWord(const VlWide<6>& out, int idxFromMSB) {
    // MeshOut: [doneMask, maxCycles, totRetired, totMmaOps, totDma, gmemRdData]
    return out[5 - idxFromMSB];
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto tests = getTileCoSimTests();
    // Run 4-head Transformer Attention + GEMM concurrently across all 4 cores of the 2x2 Mesh!
    // Core 0: fused_flash_attn_4x4 (Head 0)
    // Core 1: fused_flash_attn_4x4 (Head 1)
    // Core 2: warpSpec_gemm_4x8x4  (FFN Up Projection, 2 warps!)
    // Core 3: tileGemm_4x4_wmma    (FFN Down Projection)
    const TileCoSimTest* coreTests[4] = { &tests[3], &tests[3], &tests[2], &tests[1] };

    auto* dut = new VLambdaGPU_RTL_Mesh_lambdaMesh2x2;
    auto tick = [&]() {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
    };

    dut->rst = 1;
    dut->_gen_startMask = 0;
    dut->_gen_numWarpsCfg = 2;
    dut->_gen_coreSel = 0;
    dut->_gen_imemWrEn = 0; dut->_gen_imemWrAddr = 0; dut->_gen_imemWrData = 0;
    dut->_gen_gmemWrEn = 0; dut->_gen_gmemWrAddr = 0; dut->_gen_gmemWrData = 0;
    dut->_gen_gmemRdAddr = 0;
    tick(); tick();
    dut->rst = 0;

    // Preload all 4 cores
    for (int c = 0; c < 4; ++c) {
        dut->_gen_coreSel = c;
        const auto& t = *coreTests[c];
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
    }

    // Launch ALL 4 cores simultaneously!
    // Note: cores 0,1,3 use 1 warp (for single-warp kernels, set numWarpsCfg=2 only if warp-safe;
    // let's launch Core 2 with numWarps=2 and Cores 0,1,3 with numWarps=1 cleanly via staggered 1-cycle startMask!)
    dut->_gen_numWarpsCfg = 1;
    dut->_gen_startMask = 0b1011; // Cores 0, 1, 3 with 1 warp
    tick();
    dut->_gen_numWarpsCfg = 2;
    dut->_gen_startMask = 0b0100; // Core 2 with 2 warps (Producer + Consumer)
    tick();
    dut->_gen_startMask = 0;

    bool finished = false;
    uint32_t wallCycles = 0;
    for (int cyc = 0; cyc < 5000; ++cyc) {
        tick();
        wallCycles++;
        if ((getWord(dut->out, 0) & 0xF) == 0xF) {
            finished = true;
            break;
        }
    }

    uint32_t totRet = getWord(dut->out, 2);
    uint32_t totMma = getWord(dut->out, 3);
    uint32_t totDma = getWord(dut->out, 4);

    if (!finished) {
        std::cerr << "[FAIL] 2x2 Mesh TIMEOUT! doneMask=0x" << std::hex << getWord(dut->out, 0) << std::dec << "\n";
        delete dut;
        return 1;
    }

    // Verify ALL 4 cores' outputs bit-for-bit against Lean Golden Model!
    for (int c = 0; c < 4; ++c) {
        dut->_gen_coreSel = c;
        const auto& t = *coreTests[c];
        for (const auto& [addr, exp] : t.expected) {
            dut->_gen_gmemRdAddr = addr;
            dut->eval();
            uint32_t got = getWord(dut->out, 5);
            if (got != exp) {
                std::cerr << "[FAIL] Mesh Core " << c << " (" << t.name << ") GMEM[" << addr
                          << "]: got " << got << ", expected " << exp << "\n";
                delete dut;
                return 1;
            }
        }
    }

    std::cout << "\n=== λ-GPU Phase 4 — 2×2 Multi-Core Mesh (4 Cores, 64 MACs/cyc Peak) ===\n";
    std::cout << "  Core (0,0): fused_flash_attn_4x4 (Attention Head 0)  [PASS]\n";
    std::cout << "  Core (0,1): fused_flash_attn_4x4 (Attention Head 1)  [PASS]\n";
    std::cout << "  Core (1,0): warpSpec_gemm_4x8x4  (2-Warp FFN Up)     [PASS]\n";
    std::cout << "  Core (1,1): tileGemm_4x4_wmma    (FFN Down)          [PASS]\n";
    std::cout << "  Wall Cycles: " << wallCycles
              << " | Aggregate Retired: " << totRet
              << " | Aggregate Matrix MACs: " << totMma
              << " | Aggregate DMA Tiles: " << totDma
              << " | Effective MACs/cyc: " << std::fixed << std::setprecision(2)
              << ((double)totMma / (double)wallCycles) << "\n";
    std::cout << "ALL 4/4 MESH CORES PASSED BIT-FOR-BIT IN VERILATOR!\n";
    delete dut;
    return 0;
}
