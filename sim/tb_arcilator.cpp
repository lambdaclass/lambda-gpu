#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <deque>
#include <vector>

#include "../gen/PipedTileCore_arc.h"
#include "../gen/v2_golden_tests.h"

struct DramResp {
  int ready_cycle;
  uint8_t tag;
  uint32_t d[4];
};

static inline void step_clk(ArcPipedTileCore& dut) {
  dut.set_clock(0);
  dut.eval();
  dut.set_clock(1);
  dut.eval();
  dut.set_clock(0);
  dut.eval();
}

struct ArcRunResult {
  bool pass;
  uint64_t wall_cycles;
  uint32_t perf_cycles;
  uint32_t mma_ops;
};

static ArcRunResult run_kernel(const V2KernelTest& t, int dram_latency, bool check_golden) {
  ArcPipedTileCore dut;
  std::vector<uint32_t> gmem(512, 0);
  for (int i = 0; i < t.init_len; ++i) gmem[i] = t.init_gmem[i];

  uint64_t wall = 0;
  dut.set_reset(1);
  dut.set_start_run(0);
  dut.set_warp_enable_mask(t.warp_mask);
  dut.set_core_id(0);
  dut.set_block_id(0);
  dut.set_grid_dim(1);
  dut.set_imem_we(0);
  dut.set_imem_waddr(0);
  dut.set_imem_wdata(0);
  dut.set_ext_req_ready(1);
  dut.set_ext_resp_valid(0);
  dut.set_ext_resp_tag(0);
  dut.set_ext_resp_d0(0);
  dut.set_ext_resp_d1(0);
  dut.set_ext_resp_d2(0);
  dut.set_ext_resp_d3(0);
  dut.set_noc_rx_valid(0);
  dut.set_noc_rx_q(0);
  dut.set_noc_rx_row(0);
  dut.set_noc_rx_d0(0);
  dut.set_noc_rx_d1(0);
  dut.set_noc_rx_d2(0);
  dut.set_noc_rx_d3(0);
  dut.set_noc_tx_ready(1);
  step_clk(dut); wall++;
  step_clk(dut); wall++;
  dut.set_reset(0);

  for (int i = 0; i < t.imem_len; ++i) {
    dut.set_imem_we(1);
    dut.set_imem_waddr(static_cast<uint8_t>(i));
    dut.set_imem_wdata(t.imem[i]);
    step_clk(dut); wall++;
  }
  dut.set_imem_we(0);
  dut.set_imem_waddr(0);
  dut.set_imem_wdata(0);

  dut.set_start_run(1);
  step_clk(dut); wall++;
  dut.set_start_run(0);

  std::deque<DramResp> dram_pipe;
  const int max_cycles = 20000;
  int cyc = 0;

  for (; cyc < max_cycles; ++cyc) {
    if (!dram_pipe.empty() && dram_pipe.front().ready_cycle <= cyc) {
      const auto& r = dram_pipe.front();
      dut.set_ext_resp_valid(1);
      dut.set_ext_resp_tag(r.tag);
      dut.set_ext_resp_d0(r.d[0]);
      dut.set_ext_resp_d1(r.d[1]);
      dut.set_ext_resp_d2(r.d[2]);
      dut.set_ext_resp_d3(r.d[3]);
    } else {
      dut.set_ext_resp_valid(0);
      dut.set_ext_resp_tag(0);
      dut.set_ext_resp_d0(0);
      dut.set_ext_resp_d1(0);
      dut.set_ext_resp_d2(0);
      dut.set_ext_resp_d3(0);
    }

    dut.eval();

    if (dut.get_ext_req_valid()) {
      uint32_t addr = dut.get_ext_req_addr();
      if (dut.get_ext_req_we()) {
        uint8_t wm = dut.get_ext_req_wmask();
        uint32_t wd[4] = {
          dut.get_ext_req_wdata0(), dut.get_ext_req_wdata1(),
          dut.get_ext_req_wdata2(), dut.get_ext_req_wdata3()
        };
        for (int k = 0; k < 4; ++k) {
          if (((wm >> k) & 1) && (addr + k < gmem.size())) {
            gmem[addr + k] = wd[k];
          }
        }
      } else {
        bool is_burst = dut.get_ext_req_burst() != 0;
        int nbeats = is_burst ? 4 : 1;
        uint8_t base_tag = dut.get_ext_req_tag();
        for (int b = 0; b < nbeats; ++b) {
          DramResp resp;
          resp.ready_cycle = cyc + dram_latency + b;
          resp.tag = is_burst ? static_cast<uint8_t>((base_tag & ~0x0Cu) | ((b & 3) << 2)) : base_tag;
          for (int k = 0; k < 4; ++k) {
            uint32_t idx = addr + b * 4 + k;
            resp.d[k] = (idx < gmem.size()) ? gmem[idx] : 0;
          }
          dram_pipe.push_back(resp);
        }
      }
    }

    bool popped = (!dram_pipe.empty() && dram_pipe.front().ready_cycle <= cyc);
    step_clk(dut); wall++;
    if (popped) dram_pipe.pop_front();

    if (dut.get_done() && dram_pipe.empty()) break;
  }

  bool ok = (cyc < max_cycles);
  if (ok && check_golden) {
    for (int i = 0; i < t.check_len; ++i) {
      uint32_t got = gmem[t.check_off + i];
      uint32_t exp = t.exp_gmem[i];
      if (got != exp) {
        std::printf("[ARC FAIL] %-28s (DRAM=%2d): gmem[%d] = 0x%08x, expected 0x%08x\n",
                    t.name, dram_latency, t.check_off + i, got, exp);
        ok = false;
        break;
      }
    }
  } else if (!ok) {
    std::printf("[ARC FAIL] %-28s (DRAM=%2d): TIMEOUT after %d cycles!\n", t.name, dram_latency, max_cycles);
  }
  return {ok, wall, dut.get_perf_cycles_out(), dut.get_perf_mma_out()};
}

int main(int argc, char** argv) {
  bool bench_only = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  int bench_iters = (argc > 2) ? std::atoi(argv[2]) : 25;

  if (!bench_only) {
    int fails = 0;
    uint64_t total_cycles = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int lat : {1, 50}) {
      for (int i = 0; i < kNumV2Tests; ++i) {
        auto r = run_kernel(*kAllV2Tests[i], lat, true);
        total_cycles += r.wall_cycles;
        if (!r.pass) fails++;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double kcps = (ms > 0.0) ? (static_cast<double>(total_cycles) / ms) : 0.0;
    if (fails != 0) {
      std::printf("[ARC FAIL] %d / %d runs failed!\n", fails, kNumV2Tests * 2);
      return 1;
    }
    std::printf("  [ARC EXEC PASS] ALL %d/%d CIRCT arcilator compiled runs (20 kernels x {1c, 50c DRAM}) PASSED BIT-FOR-BIT!\n",
                kNumV2Tests * 2, kNumV2Tests * 2);
    std::printf("  [ARC SPEED]     %llu cycles in %.2f ms -> %.1f kCycles/sec (%.3f MHz sim)\n",
                static_cast<unsigned long long>(total_cycles), ms, kcps, kcps / 1000.0);
  }

  // Dedicated steady-state throughput benchmark (25x full 20-kernel 1c suite)
  uint64_t bench_cycles = 0;
  auto b0 = std::chrono::steady_clock::now();
  for (int it = 0; it < bench_iters; ++it) {
    for (int i = 0; i < kNumV2Tests; ++i) {
      auto r = run_kernel(*kAllV2Tests[i], 1, false);
      if (!r.pass) return 1;
      bench_cycles += r.wall_cycles;
    }
  }
  auto b1 = std::chrono::steady_clock::now();
  double bms = std::chrono::duration<double, std::milli>(b1 - b0).count();
  double bkcps = (bms > 0.0) ? (static_cast<double>(bench_cycles) / bms) : 0.0;
  std::printf("  [ARC BENCH %dx] %llu cycles in %.2f ms -> %.1f kCycles/sec (%.3f MHz sim)\n",
              bench_iters, static_cast<unsigned long long>(bench_cycles), bms, bkcps, bkcps / 1000.0);
  return 0;
}
