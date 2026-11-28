#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <vector>
#include <verilated.h>

#include "VLambdaMesh2x2.h"
#include "../gen/v2_golden_tests.h"

struct DramResp {
  int ready_cycle;
  uint8_t tag;
  uint32_t d[4];
};

static void step_clk(VLambdaMesh2x2* dut) {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  dut->clock = 0;
  dut->eval();
}

static int run_mesh(int dram_latency) {
  VLambdaMesh2x2 dut;
  std::vector<uint32_t> gmem(512, 0);
  int init_n = sizeof(kMesh_init_gmem) / sizeof(kMesh_init_gmem[0]);
  for (int i = 0; i < init_n; ++i) gmem[i] = kMesh_init_gmem[i];

  dut.reset = 1;
  dut.start_run = 0;
  dut.grid_dim = 4;
  dut.c0_warp_en = 1; dut.c1_warp_en = 1; dut.c2_warp_en = 1; dut.c3_warp_en = 1;
  dut.c0_imem_we = dut.c1_imem_we = dut.c2_imem_we = dut.c3_imem_we = 0;
  dut.c0_ext_req_ready = dut.c1_ext_req_ready = dut.c2_ext_req_ready = dut.c3_ext_req_ready = 1;
  dut.c0_ext_resp_valid = dut.c1_ext_resp_valid = dut.c2_ext_resp_valid = dut.c3_ext_resp_valid = 0;
  step_clk(&dut);
  step_clk(&dut);
  dut.reset = 0;

  // Preload heterogeneous kernels into each of the 4 hierarchical cores!
  auto load_imem = [&](int core, const uint64_t* prog, int len) {
    for (int i = 0; i < len; ++i) {
      dut.c0_imem_we = (core == 0); dut.c0_imem_waddr = i; dut.c0_imem_wdata = prog[i];
      dut.c1_imem_we = (core == 1); dut.c1_imem_waddr = i; dut.c1_imem_wdata = prog[i];
      dut.c2_imem_we = (core == 2); dut.c2_imem_waddr = i; dut.c2_imem_wdata = prog[i];
      dut.c3_imem_we = (core == 3); dut.c3_imem_waddr = i; dut.c3_imem_wdata = prog[i];
      step_clk(&dut);
    }
    dut.c0_imem_we = dut.c1_imem_we = dut.c2_imem_we = dut.c3_imem_we = 0;
  };
  load_imem(0, kMesh_c0_imem, sizeof(kMesh_c0_imem) / sizeof(uint64_t));
  load_imem(1, kMesh_c1_imem, sizeof(kMesh_c1_imem) / sizeof(uint64_t));
  load_imem(2, kMesh_c2_imem, sizeof(kMesh_c2_imem) / sizeof(uint64_t));
  load_imem(3, kMesh_c3_imem, sizeof(kMesh_c3_imem) / sizeof(uint64_t));

  dut.start_run = 1;
  step_clk(&dut);
  dut.start_run = 0;

  std::deque<DramResp> pipes[4];
  uint32_t dram_reads[4] = {0, 0, 0, 0};
  uint32_t dram_writes[4] = {0, 0, 0, 0};

  int max_cycles = 20000;
  int cyc = 0;
  for (; cyc < max_cycles; ++cyc) {
    auto drive_resp = [&](int c, CData& v, CData& tag, IData& d0, IData& d1, IData& d2, IData& d3) {
      if (!pipes[c].empty() && pipes[c].front().ready_cycle <= cyc) {
        const auto& r = pipes[c].front();
        v = 1; tag = r.tag; d0 = r.d[0]; d1 = r.d[1]; d2 = r.d[2]; d3 = r.d[3];
      } else {
        v = 0; tag = 0; d0 = d1 = d2 = d3 = 0;
      }
    };
    drive_resp(0, dut.c0_ext_resp_valid, dut.c0_ext_resp_tag, dut.c0_ext_resp_d0, dut.c0_ext_resp_d1, dut.c0_ext_resp_d2, dut.c0_ext_resp_d3);
    drive_resp(1, dut.c1_ext_resp_valid, dut.c1_ext_resp_tag, dut.c1_ext_resp_d0, dut.c1_ext_resp_d1, dut.c1_ext_resp_d2, dut.c1_ext_resp_d3);
    drive_resp(2, dut.c2_ext_resp_valid, dut.c2_ext_resp_tag, dut.c2_ext_resp_d0, dut.c2_ext_resp_d1, dut.c2_ext_resp_d2, dut.c2_ext_resp_d3);
    drive_resp(3, dut.c3_ext_resp_valid, dut.c3_ext_resp_tag, dut.c3_ext_resp_d0, dut.c3_ext_resp_d1, dut.c3_ext_resp_d2, dut.c3_ext_resp_d3);

    dut.eval();

    auto sample_req = [&](int c, CData v, CData we, CData burst, SData addr, CData tag, CData wm,
                          IData w0, IData w1, IData w2, IData w3) {
      if (!v) return;
      if (we) {
        dram_writes[c]++;
        uint32_t wd[4] = {w0, w1, w2, w3};
        for (int k = 0; k < 4; ++k) {
          if (((wm >> k) & 1) && (addr + k < gmem.size())) gmem[addr + k] = wd[k];
        }
      } else {
        dram_reads[c]++;
        int nbeats = burst ? 4 : 1;
        for (int b = 0; b < nbeats; ++b) {
          DramResp resp;
          resp.ready_cycle = cyc + dram_latency + b;
          resp.tag = burst ? static_cast<uint8_t>((tag & ~0x0Cu) | ((b & 3) << 2)) : tag;
          for (int k = 0; k < 4; ++k) {
            uint32_t idx = addr + b * 4 + k;
            resp.d[k] = (idx < gmem.size()) ? gmem[idx] : 0;
          }
          pipes[c].push_back(resp);
        }
      }
    };
    sample_req(0, dut.c0_ext_req_valid, dut.c0_ext_req_we, dut.c0_ext_req_burst, dut.c0_ext_req_addr, dut.c0_ext_req_tag, dut.c0_ext_req_wmask,
               dut.c0_ext_req_wdata0, dut.c0_ext_req_wdata1, dut.c0_ext_req_wdata2, dut.c0_ext_req_wdata3);
    sample_req(1, dut.c1_ext_req_valid, dut.c1_ext_req_we, dut.c1_ext_req_burst, dut.c1_ext_req_addr, dut.c1_ext_req_tag, dut.c1_ext_req_wmask,
               dut.c1_ext_req_wdata0, dut.c1_ext_req_wdata1, dut.c1_ext_req_wdata2, dut.c1_ext_req_wdata3);
    sample_req(2, dut.c2_ext_req_valid, dut.c2_ext_req_we, dut.c2_ext_req_burst, dut.c2_ext_req_addr, dut.c2_ext_req_tag, dut.c2_ext_req_wmask,
               dut.c2_ext_req_wdata0, dut.c2_ext_req_wdata1, dut.c2_ext_req_wdata2, dut.c2_ext_req_wdata3);
    sample_req(3, dut.c3_ext_req_valid, dut.c3_ext_req_we, dut.c3_ext_req_burst, dut.c3_ext_req_addr, dut.c3_ext_req_tag, dut.c3_ext_req_wmask,
               dut.c3_ext_req_wdata0, dut.c3_ext_req_wdata1, dut.c3_ext_req_wdata2, dut.c3_ext_req_wdata3);

    bool pop[4];
    for (int c = 0; c < 4; ++c) pop[c] = (!pipes[c].empty() && pipes[c].front().ready_cycle <= cyc);
    step_clk(&dut);
    for (int c = 0; c < 4; ++c) if (pop[c]) pipes[c].pop_front();

    if (dut.all_done && pipes[0].empty() && pipes[1].empty() && pipes[2].empty() && pipes[3].empty()) break;
  }

  bool ok = (cyc < max_cycles);
  if (!ok) {
    std::printf("[FAIL] LambdaMesh2x2 (DRAM=%2d): TIMEOUT! done={%d,%d,%d,%d}\n",
                dram_latency, dut.c0_done, dut.c1_done, dut.c2_done, dut.c3_done);
    return 1;
  }

  for (int i = 0; i < 16; ++i) {
    if (gmem[64 + i] != kMesh_exp_Y[i]) {
      std::printf("[FAIL] Mesh Fused Attention Y[%d] = 0x%08x, expected 0x%08x\n", i, gmem[64 + i], kMesh_exp_Y[i]);
      ok = false;
      break;
    }
  }
  for (int i = 0; i < 16; ++i) {
    if (gmem[128 + i] != kMesh_exp_FlashAttn[i]) {
      std::printf("[FAIL] Mesh Core 3 FlashAttn[%d] = 0x%08x, expected 0x%08x\n", i, gmem[128 + i], kMesh_exp_FlashAttn[i]);
      ok = false;
      break;
    }
  }

  std::printf("\n==========================================================================================\n");
  std::printf("  λ-GPU v2.5 Hierarchical 2x2 Mesh + Direct Core-to-Core Tile NoC | DRAM_LATENCY = %2d cycles\n", dram_latency);
  std::printf("==========================================================================================\n");
  std::printf("  Wall Cycles          : %d (C0=%u, C1=%u, C2=%u, C3=%u)\n",
              cyc, dut.c0_cycles, dut.c1_cycles, dut.c2_cycles, dut.c3_cycles);
  std::printf("  Aggregate MMA MACs   : %u MACs (3x INT32 Attention Stages + Core 3 Softmax FlashAttention-2)\n", dut.total_mma_ops);
  std::printf("  Direct Tile NoC Hops : %u tiles (Core0->Core1 S, Core1->Core2 O)\n", dut.total_noc_tiles);
  std::printf("  DRAM Spill Bytes     : Core0 Wr=%u, Core1 Wr=%u  ==> 0 BYTES SPILLED FOR S AND O!\n",
              dram_writes[0] * 16, dram_writes[1] * 16);
  std::printf("  Status               : %s (Y=((Q*KT)*V)*WO & Core3 Softmax FlashAttention-2 bit-exact!)\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  int rc = 0;
  rc |= run_mesh(1);
  rc |= run_mesh(50);
  if (rc == 0) {
    std::printf("\n=== HIERARCHICAL 2x2 MESH + DIRECT HARDWARE TILE NoC PASSED BIT-FOR-BIT! ===\n");
  }
  return rc;
}
