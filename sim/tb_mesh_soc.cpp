#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <vector>
#include <verilated.h>

#include "VLambdaMesh2x2SoC.h"
#include "../gen/v2_golden_tests.h"
#include "../gen/gpu_soc_csr.h"

struct AxiReadResp {
  int ready_cycle;
  uint16_t id;
  uint8_t last;
  uint32_t d[4];
};
struct AxiWriteAddr { uint16_t id; uint32_t addr; };
struct AxiWriteData { uint32_t d[4]; uint16_t strb; };

struct SocEnv {
  VLambdaMesh2x2SoC dut;
  std::vector<uint32_t> gmem;
  std::deque<AxiReadResp> r_pipe;
  std::deque<AxiWriteAddr> aw_q;
  std::deque<AxiWriteData> w_q;
  std::deque<uint16_t> b_q;
  int cyc = 0;
  int dram_latency = 1;
  uint32_t ar_beats = 0, aw_beats = 0, w_beats = 0, b_beats = 0;
  uint32_t core_writes[4] = {0, 0, 0, 0};

  void tick(bool stress_bp = true) {
    // Staggered backpressure on unified 128-bit AXI4 DRAM Slave!
    dut.m_axi_arready = stress_bp ? (((cyc % 3) != 0) ? 1 : 0) : 1;
    dut.m_axi_awready = stress_bp ? (((cyc % 4) == 1 || (cyc % 4) == 2) ? 1 : 0) : 1;
    dut.m_axi_wready  = stress_bp ? (((cyc % 4) == 2 || (cyc % 4) == 3) ? 1 : 0) : 1;

    if (!r_pipe.empty() && r_pipe.front().ready_cycle <= cyc) {
      const auto& r = r_pipe.front();
      dut.m_axi_rvalid = 1; dut.m_axi_rid = r.id; dut.m_axi_rresp = 0; dut.m_axi_rlast = r.last;
      for (int k = 0; k < 4; ++k) dut.m_axi_rdata[k] = r.d[k];
    } else {
      dut.m_axi_rvalid = 0; dut.m_axi_rid = 0; dut.m_axi_rlast = 0;
      for (int k = 0; k < 4; ++k) dut.m_axi_rdata[k] = 0;
    }

    if (!b_q.empty()) {
      dut.m_axi_bvalid = 1; dut.m_axi_bid = b_q.front(); dut.m_axi_bresp = 0;
    } else {
      dut.m_axi_bvalid = 0; dut.m_axi_bid = 0;
    }

    dut.eval();

    if (dut.m_axi_arvalid && dut.m_axi_arready) {
      ar_beats++;
      uint32_t waddr = dut.m_axi_araddr >> 2;
      int nbeats = static_cast<int>(dut.m_axi_arlen) + 1;
      for (int b = 0; b < nbeats; ++b) {
        AxiReadResp resp;
        resp.ready_cycle = cyc + dram_latency + b;
        resp.id = static_cast<uint16_t>(dut.m_axi_arid);
        resp.last = (b == nbeats - 1) ? 1 : 0;
        for (int k = 0; k < 4; ++k) {
          uint32_t idx = waddr + b * 4 + k;
          resp.d[k] = (idx < gmem.size()) ? gmem[idx] : 0;
        }
        r_pipe.push_back(resp);
      }
    }
    if (dut.m_axi_awvalid && dut.m_axi_awready) {
      aw_beats++;
      uint16_t id = static_cast<uint16_t>(dut.m_axi_awid);
      core_writes[(id >> 8) & 3]++;
      aw_q.push_back({id, static_cast<uint32_t>(dut.m_axi_awaddr)});
    }
    if (dut.m_axi_wvalid && dut.m_axi_wready) {
      w_beats++;
      AxiWriteData wd;
      for (int k = 0; k < 4; ++k) wd.d[k] = dut.m_axi_wdata[k];
      wd.strb = static_cast<uint16_t>(dut.m_axi_wstrb);
      w_q.push_back(wd);
    }
    while (!aw_q.empty() && !w_q.empty()) {
      auto aw = aw_q.front(); aw_q.pop_front();
      auto wd = w_q.front();  w_q.pop_front();
      uint32_t waddr = aw.addr >> 2;
      for (int k = 0; k < 4; ++k) {
        uint8_t lane_strb = (wd.strb >> (4 * k)) & 0xF;
        if (lane_strb && (waddr + k < gmem.size())) {
          uint32_t cur = gmem[waddr + k], mask = 0;
          for (int b = 0; b < 4; ++b) if ((lane_strb >> b) & 1) mask |= (0xFFu << (8 * b));
          gmem[waddr + k] = (cur & ~mask) | (wd.d[k] & mask);
        }
      }
      b_q.push_back(aw.id);
    }

    bool pop_r = dut.m_axi_rvalid && dut.m_axi_rready;
    bool pop_b = dut.m_axi_bvalid && dut.m_axi_bready;
    dut.clock = 1; dut.eval();
    dut.clock = 0; dut.eval();
    if (pop_r && !r_pipe.empty()) r_pipe.pop_front();
    if (pop_b && !b_q.empty()) { b_q.pop_front(); b_beats++; }
    cyc++;
  }

  // Standard ARM AMBA AXI4-Lite 32-bit Host Write transaction
  void axil_write(uint16_t addr, uint32_t data) {
    dut.s_axil_awvalid = 1; dut.s_axil_awaddr = addr;
    dut.s_axil_wvalid  = 1; dut.s_axil_wdata  = data; dut.s_axil_wstrb = 0xF;
    dut.s_axil_bready  = 0; // intentionally hold BREADY=0 for 1 cycle to test AXI4-Lite stability HAssert!
    bool aw_done = false, w_done = false;
    while (!aw_done || !w_done) {
      dut.eval();
      bool aw_ok = dut.s_axil_awvalid && dut.s_axil_awready;
      bool w_ok  = dut.s_axil_wvalid  && dut.s_axil_wready;
      tick();
      if (aw_ok) { aw_done = true; dut.s_axil_awvalid = 0; }
      if (w_ok)  { w_done  = true; dut.s_axil_wvalid  = 0; }
    }
    tick(); // 1 cycle with BVALID=1 && BREADY=0!
    dut.s_axil_bready = 1;
    while (!dut.s_axil_bvalid) tick();
    tick();
    dut.s_axil_bready = 0;
  }

  // Standard ARM AMBA AXI4-Lite 32-bit Host Read transaction
  uint32_t axil_read(uint16_t addr) {
    dut.s_axil_arvalid = 1; dut.s_axil_araddr = addr;
    dut.s_axil_rready  = 0; // hold RREADY=0 for 1 cycle to test RVALID/RDATA stability HAsserts!
    while (true) {
      dut.eval();
      bool ok = dut.s_axil_arvalid && dut.s_axil_arready;
      tick();
      if (ok) { dut.s_axil_arvalid = 0; break; }
    }
    tick(); // 1 cycle with RVALID=1 && RREADY=0!
    dut.s_axil_rready = 1;
    while (!dut.s_axil_rvalid) tick();
    uint32_t val = dut.s_axil_rdata;
    tick();
    dut.s_axil_rready = 0;
    return val;
  }
};

static bool run_soc(int dram_latency) {
  SocEnv env;
  env.dram_latency = dram_latency;
  env.gmem.assign(512, 0);
  int init_n = sizeof(kMesh_init_gmem) / sizeof(kMesh_init_gmem[0]);
  for (int i = 0; i < init_n; ++i) env.gmem[i] = kMesh_init_gmem[i];

  auto& d = env.dut;
  d.reset = 1;
  d.imem_we = 0; d.imem_core_sel = 0; d.imem_waddr = 0; d.imem_wdata = 0;
  d.s_axil_awvalid = 0; d.s_axil_awaddr = 0; d.s_axil_wvalid = 0; d.s_axil_wdata = 0; d.s_axil_wstrb = 0;
  d.s_axil_bready = 0; d.s_axil_arvalid = 0; d.s_axil_araddr = 0; d.s_axil_rready = 0;
  d.m_axi_awready = 0; d.m_axi_wready = 0; d.m_axi_bvalid = 0; d.m_axi_bid = 0; d.m_axi_bresp = 0;
  d.m_axi_arready = 0; d.m_axi_rvalid = 0; d.m_axi_rid = 0; d.m_axi_rresp = 0; d.m_axi_rlast = 0;
  for (int k = 0; k < 4; ++k) d.m_axi_rdata[k] = 0;
  env.tick(false); env.tick(false);
  d.reset = 0;

  // Load 4 distinct heterogeneous programs into Core 0..3 IMEMs
  const uint64_t* progs[4] = {kMesh_c0_imem, kMesh_c1_imem, kMesh_c2_imem, kMesh_c3_imem};
  int lens[4] = {
    (int)(sizeof(kMesh_c0_imem)/sizeof(uint64_t)),
    (int)(sizeof(kMesh_c1_imem)/sizeof(uint64_t)),
    (int)(sizeof(kMesh_c2_imem)/sizeof(uint64_t)),
    (int)(sizeof(kMesh_c3_imem)/sizeof(uint64_t))
  };
  for (int c = 0; c < 4; ++c) {
    for (int i = 0; i < lens[c]; ++i) {
      d.imem_we = 1; d.imem_core_sel = c; d.imem_waddr = i; d.imem_wdata = progs[c][i];
      env.tick(false);
    }
  }
  d.imem_we = 0;

  // Drive GPU SoC purely through standard ARM AXI4-Lite CSRs (auto-generated gpu_soc_csr.h!)
  env.axil_write(GPU_CSR_WARP_MASK, 0x00001111u); // enable Warp 0 on all 4 cores!
  env.axil_write(GPU_CSR_GRID_DIM,  4u);
  int t_start = env.cyc;
  env.axil_write(GPU_CSR_CTRL_START, 1u);

  // Poll GPU_CSR_STATUS_DONE via AXI4-Lite until all 4 cores finish
  int polls = 0;
  while (polls < 2000) {
    for (int k = 0; k < 8; ++k) env.tick(true);
    if (env.axil_read(GPU_CSR_STATUS_DONE) & 1u) break;
    polls++;
  }
  // Drain any final in-flight AXI4 write beats
  for (int k = 0; k < 20; ++k) env.tick(true);
  int wall_cyc = env.cyc - t_start;

  uint32_t perf_cyc = env.axil_read(GPU_CSR_PERF_CYCLES);
  uint32_t perf_ret = env.axil_read(GPU_CSR_PERF_RETIRED);
  uint32_t perf_mma = env.axil_read(GPU_CSR_PERF_MMA_OPS);

  bool ok = (polls < 2000);
  // Check Core 2 output Y = ((Q*K^T)*V)*W_O at GMEM[64..79]
  for (int i = 0; i < 16; ++i) {
    if (env.gmem[64 + i] != kMesh_exp_Y[i]) {
      std::printf("  [MISMATCH Y] idx=%d got=0x%08x exp=0x%08x\n", i, env.gmem[64 + i], kMesh_exp_Y[i]);
      ok = false;
    }
  }
  // Check Core 3 concurrent Mixed-Precision Online-Softmax FlashAttention-2 FP32 output at GMEM[128..143]
  for (int i = 0; i < 16; ++i) {
    if (env.gmem[128 + i] != kMesh_exp_FlashAttn[i]) {
      std::printf("  [MISMATCH FlashAttn] idx=%d got=0x%08x exp=0x%08x\n", i, env.gmem[128 + i], kMesh_exp_FlashAttn[i]);
      ok = false;
    }
  }
  // Verify ZERO DRAM spill for Core 0 & Core 1 intermediates S & O!
  if (env.core_writes[0] != 0 || env.core_writes[1] != 0) {
    std::printf("  [FAIL] Unexpected DRAM writes from Core0=%u Core1=%u\n", env.core_writes[0], env.core_writes[1]);
    ok = false;
  }

  std::printf("  [%s] LambdaMesh2x2SoC | DRAM_LAT=%2d | wall=%3d | CSR(cyc=%u ret=%u mma=%u) | AXI4 AR=%u AW=%u W=%u B=%u | CoreWr=[%u,%u,%u,%u]\n",
              ok ? "PASS" : "FAIL", dram_latency, wall_cyc, perf_cyc, perf_ret, perf_mma,
              env.ar_beats, env.aw_beats, env.w_beats, env.b_beats,
              env.core_writes[0], env.core_writes[1], env.core_writes[2], env.core_writes[3]);
  return ok;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  std::printf("==============================================================================================\n");
  std::printf("  λ-GPU v2.5 Full SoC Verification (`LambdaMesh2x2SoC`)\n");
  std::printf("  Cores 0-2 Zero-Spill Tile-NoC Attention + Core 3 Live Softmax FlashAttention-2 + 55 HAsserts!\n");
  std::printf("==============================================================================================\n");
  bool ok = true;
  ok &= run_soc(1);
  ok &= run_soc(50);
  std::printf("==============================================================================================\n");
  if (!ok) {
    std::printf("[FAIL] LambdaMesh2x2SoC verification FAILED!\n");
    return 1;
  }
  std::printf("=== FULL 4-CORE AXI4+AXI4-LITE GPU SoC PASSED BIT-FOR-BIT WITH 0 DRAM SPILL & 0 HASSERT VIOLATIONS ===\n");
  return 0;
}
