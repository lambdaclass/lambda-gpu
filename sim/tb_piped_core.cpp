#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <deque>
#include <vector>
#include <verilated.h>

#include "VPipedTileCore.h"
#include "../gen/v2_golden_tests.h"

static float u32_to_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static double bf16_to_f64(uint32_t w) {
  return (double)u32_to_f32((w & 0xFFFFu) << 16);
}

struct DramResp {
  int ready_cycle;
  uint8_t tag;
  uint32_t d[4];
};

static void step_clk(VPipedTileCore* dut) {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  dut->clock = 0;
  dut->eval();
}

struct RunStats {
  bool pass;
  uint32_t cycles;
  uint32_t retired;
  uint32_t mma_ops;
  uint32_t dma_tiles;
  uint32_t dram_stalls;
  uint32_t dram_reads;
  uint32_t dram_writes;
};

static RunStats run_kernel(const V2KernelTest& t, int dram_latency) {
  VPipedTileCore dut;
  std::vector<uint32_t> gmem(512, 0);
  for (int i = 0; i < t.init_len; ++i) gmem[i] = t.init_gmem[i];

  // Reset
  dut.reset = 1;
  dut.start_run = 0;
  dut.warp_enable_mask = t.warp_mask;
  dut.core_id = 0;
  dut.block_id = 0;
  dut.grid_dim = 1;
  dut.imem_we = 0;
  dut.imem_waddr = 0;
  dut.imem_wdata = 0;
  dut.ext_req_ready = 1;
  dut.ext_resp_valid = 0;
  dut.ext_resp_tag = 0;
  dut.ext_resp_d0 = dut.ext_resp_d1 = dut.ext_resp_d2 = dut.ext_resp_d3 = 0;
  dut.noc_rx_valid = 0;
  dut.noc_rx_q = 0;
  dut.noc_rx_row = 0;
  dut.noc_rx_d0 = dut.noc_rx_d1 = dut.noc_rx_d2 = dut.noc_rx_d3 = 0;
  dut.noc_tx_ready = 1;
  step_clk(&dut);
  step_clk(&dut);
  dut.reset = 0;

  // Preload IMEM
  for (int i = 0; i < t.imem_len; ++i) {
    dut.imem_we = 1;
    dut.imem_waddr = i;
    dut.imem_wdata = t.imem[i];
    step_clk(&dut);
  }
  dut.imem_we = 0;
  dut.imem_waddr = 0;
  dut.imem_wdata = 0;

  // Pulse start_run
  dut.start_run = 1;
  step_clk(&dut);
  dut.start_run = 0;

  std::deque<DramResp> dram_pipe;
  uint32_t dram_reads = 0, dram_writes = 0;
  int max_cycles = 20000;
  int cyc = 0;

  for (; cyc < max_cycles; ++cyc) {
    // Drive DRAM response if ready at this cycle
    if (!dram_pipe.empty() && dram_pipe.front().ready_cycle <= cyc) {
      const auto& r = dram_pipe.front();
      dut.ext_resp_valid = 1;
      dut.ext_resp_tag   = r.tag;
      dut.ext_resp_d0    = r.d[0];
      dut.ext_resp_d1    = r.d[1];
      dut.ext_resp_d2    = r.d[2];
      dut.ext_resp_d3    = r.d[3];
    } else {
      dut.ext_resp_valid = 0;
      dut.ext_resp_tag   = 0;
      dut.ext_resp_d0 = dut.ext_resp_d1 = dut.ext_resp_d2 = dut.ext_resp_d3 = 0;
    }

    dut.eval();

    // Sample outgoing external 128-bit DRAM request
    if (dut.ext_req_valid && dut.ext_req_ready) {
      uint32_t addr = dut.ext_req_addr;
      if (dut.ext_req_we) {
        dram_writes++;
        uint8_t wm = dut.ext_req_wmask;
        uint32_t wd[4] = {dut.ext_req_wdata0, dut.ext_req_wdata1, dut.ext_req_wdata2, dut.ext_req_wdata3};
        for (int k = 0; k < 4; ++k) {
          if (((wm >> k) & 1) && (addr + k < gmem.size())) {
            gmem[addr + k] = wd[k];
          }
        }
      } else {
        dram_reads++;
        int nbeats = dut.ext_req_burst ? 4 : 1;
        for (int b = 0; b < nbeats; ++b) {
          DramResp resp;
          resp.ready_cycle = cyc + dram_latency + b;
          uint8_t base_tag = dut.ext_req_tag;
          resp.tag = dut.ext_req_burst ? static_cast<uint8_t>((base_tag & ~0x0Cu) | ((b & 3) << 2)) : base_tag;
          for (int k = 0; k < 4; ++k) {
            uint32_t idx = addr + b * 4 + k;
            resp.d[k] = (idx < gmem.size()) ? gmem[idx] : 0;
          }
          dram_pipe.push_back(resp);
        }
      }
    }

    // Pop delivered response AFTER posedge latches it
    bool popped = (!dram_pipe.empty() && dram_pipe.front().ready_cycle <= cyc);
    step_clk(&dut);
    if (popped) dram_pipe.pop_front();

    if (dut.done && dram_pipe.empty()) break;
  }

  bool ok = (cyc < max_cycles);
  if (!ok) {
    std::printf("[FAIL] %-28s (DRAM=%2d): TIMEOUT after %d cycles!\n", t.name, dram_latency, max_cycles);
  } else {
    for (int i = 0; i < t.check_len; ++i) {
      uint32_t got = gmem[t.check_off + i];
      uint32_t exp = t.exp_gmem[i];
      if (got != exp) {
        std::printf("[FAIL] %-28s (DRAM=%2d): gmem[%d] = 0x%08x, expected 0x%08x\n",
                    t.name, dram_latency, t.check_off + i, got, exp);
        ok = false;
        break;
      }
    }
    if (ok && std::strcmp(t.name, "flash_softmax_attn_4x4") == 0 && dram_latency == 1) {
      // Independent IEEE-754 float64 reference Softmax2(Q * K^T) * V check!
      double Q[4][4], KT[4][4], V[4][4], S[4][4], P[4][4], Oref[4][4];
      for (int i = 0; i < 16; ++i) {
        Q[i/4][i%4]  = bf16_to_f64(t.init_gmem[i]);
        KT[i/4][i%4] = bf16_to_f64(t.init_gmem[16 + i]);
        V[i/4][i%4]  = bf16_to_f64(t.init_gmem[32 + i]);
      }
      double max_rowsum_err = 0.0;
      for (int r = 0; r < 4; ++r) {
        double m = -1e300;
        for (int c = 0; c < 4; ++c) {
          double acc = 0.0;
          for (int k = 0; k < 4; ++k) acc += Q[r][k] * KT[k][c];
          S[r][c] = acc;
          m = std::max(m, acc);
        }
        double sum = 0.0;
        for (int c = 0; c < 4; ++c) { P[r][c] = std::exp2(S[r][c] - m); sum += P[r][c]; }
        double hw_rowsum = 0.0;
        for (int c = 0; c < 4; ++c) {
          P[r][c] /= sum;
          hw_rowsum += bf16_to_f64(gmem[48 + r * 4 + c]);
        }
        max_rowsum_err = std::max(max_rowsum_err, std::fabs(hw_rowsum - 1.0));
      }
      double max_abs_err = 0.0, max_rel_err = 0.0;
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          double acc = 0.0;
          for (int k = 0; k < 4; ++k) acc += P[r][k] * V[k][c];
          Oref[r][c] = acc;
          double hw = (double)u32_to_f32(gmem[t.check_off + r * 4 + c]);
          double ae = std::fabs(hw - acc);
          max_abs_err = std::max(max_abs_err, ae);
          if (std::fabs(acc) > 1e-6) max_rel_err = std::max(max_rel_err, ae / std::fabs(acc));
        }
      }
      std::printf("  [IEEE-f64 FlashAttention-2 Accuracy] max|rowSum(P)-1|=%.4f, max|O_hw-O_f64|=%.4f (rel=%.2f%%)\n",
                  max_rowsum_err, max_abs_err, max_rel_err * 100.0);
    }
    if (ok && std::strcmp(t.name, "flash_online_attn_4x8") == 0 && dram_latency == 1) {
      // Independent IEEE-754 float64 full 4×8 Softmax2(Q * [K0^T | K1^T]) * [V0; V1] reference!
      double Q[4][4], KT[4][8], V[8][4], S[4][8], P[4][8];
      for (int i = 0; i < 16; ++i) {
        Q[i/4][i%4]      = bf16_to_f64(t.init_gmem[i]);
        KT[i/4][i%4]     = bf16_to_f64(t.init_gmem[16 + i]);
        KT[i/4][4 + i%4] = bf16_to_f64(t.init_gmem[32 + i]);
        V[i/4][i%4]      = bf16_to_f64(t.init_gmem[48 + i]);
        V[4 + i/4][i%4]  = bf16_to_f64(t.init_gmem[64 + i]);
      }
      for (int r = 0; r < 4; ++r) {
        double m = -1e300;
        for (int c = 0; c < 8; ++c) {
          double acc = 0.0;
          for (int k = 0; k < 4; ++k) acc += Q[r][k] * KT[k][c];
          S[r][c] = acc;
          m = std::max(m, acc);
        }
        double sum = 0.0;
        for (int c = 0; c < 8; ++c) { P[r][c] = std::exp2(S[r][c] - m); sum += P[r][c]; }
        for (int c = 0; c < 8; ++c) P[r][c] /= sum;
      }
      double max_abs_err = 0.0, max_rel_err = 0.0;
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          double acc = 0.0;
          for (int k = 0; k < 8; ++k) acc += P[r][k] * V[k][c];
          double hw = (double)u32_to_f32(gmem[t.check_off + r * 4 + c]);
          double ae = std::fabs(hw - acc);
          max_abs_err = std::max(max_abs_err, ae);
          if (std::fabs(acc) > 1e-6) max_rel_err = std::max(max_rel_err, ae / std::fabs(acc));
        }
      }
      std::printf("  [IEEE-f64 Online FlashAttention-2 4x8 (2 K/V Blks)] max|O_hw-O_f64|=%.4f (rel=%.2f%%)\n",
                  max_abs_err, max_rel_err * 100.0);
    }
  }
  return {ok, dut.perf_cycles_out, dut.perf_retired_out, dut.perf_mma_out,
          dut.perf_dma_out, dut.perf_stalls_out, dram_reads, dram_writes};
}

static int run_suite(int dram_latency) {
  std::printf("\n==========================================================================================\n");
  std::printf("  λ-GPU v2.4 PipedTileCore (6-Stage + 3-Stage MMA + Softmax ML + SyncBRAM) | DRAM_LATENCY = %2d cycles\n", dram_latency);
  std::printf("==========================================================================================\n");
  std::printf("%-28s | %6s | %6s | %6s | %5s | %6s | %6s | %s\n",
              "Kernel", "Cycles", "Ret", "MMA", "DMA", "Stalls", "Rd/Wr", "Status");
  std::printf("------------------------------------------------------------------------------------------\n");

  int fails = 0;
  RunStats s_simt{}, s_tile{}, s_lat1{}, s_lat4{}, s_gemm1{}, s_gemm2{};
  for (int i = 0; i < kNumV2Tests; ++i) {
    const auto& t = *kAllV2Tests[i];
    auto st = run_kernel(t, dram_latency);
    std::printf("%-28s | %6u | %6u | %6u | %5u | %6u | %3u/%-2u | %s\n",
                t.name, st.cycles, st.retired, st.mma_ops, st.dma_tiles, st.dram_stalls,
                st.dram_reads, st.dram_writes, st.pass ? "PASS" : "FAIL");
    if (!st.pass) fails++;
    if (std::strcmp(t.name, "matMul_4x4_simt") == 0) s_simt = st;
    if (std::strcmp(t.name, "tileGemm_4x4_wmma") == 0) s_tile = st;
    if (std::strcmp(t.name, "latHide_1warp_16w") == 0) s_lat1 = st;
    if (std::strcmp(t.name, "latHide_4warp_16w") == 0) s_lat4 = st;
    if (std::strcmp(t.name, "tiledGemm_4x16x4_1warp") == 0) s_gemm1 = st;
    if (std::strcmp(t.name, "tiledGemm_4x16x4_2warp_spec") == 0) s_gemm2 = st;
  }
  std::printf("------------------------------------------------------------------------------------------\n");
  std::printf("  * GEMM 4x4 Ablation (SIMT vs Tile W_MMA)     : %u cyc -> %u cyc (%.2fx faster!)\n",
              s_simt.cycles, s_tile.cycles, s_tile.cycles ? (double)s_simt.cycles / s_tile.cycles : 0.0);
  std::printf("  * SIMT Latency Hiding (1-Warp vs 4-Warp 16w) : %u cyc -> %u cyc (%.2fx faster!)\n",
              s_lat1.cycles, s_lat4.cycles, s_lat4.cycles ? (double)s_lat1.cycles / s_lat4.cycles : 0.0);
  std::printf("  * K-Tiled GEMM 4x16x4 (1-Warp vs 2-Warp Spec): %u cyc -> %u cyc (%.2fx faster!)\n",
              s_gemm1.cycles, s_gemm2.cycles, s_gemm2.cycles ? (double)s_gemm1.cycles / s_gemm2.cycles : 0.0);
  return fails;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    int iters = (argc > 2) ? std::atoi(argv[2]) : 25;
    uint64_t total_cycles = 0;
    auto b0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      for (int i = 0; i < kNumV2Tests; ++i) {
        auto st = run_kernel(*kAllV2Tests[i], 1);
        if (!st.pass) return 1;
        total_cycles += st.cycles + kAllV2Tests[i]->imem_len + 3;
      }
    }
    auto b1 = std::chrono::steady_clock::now();
    double bms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    double bkcps = (bms > 0.0) ? (static_cast<double>(total_cycles) / bms) : 0.0;
    std::printf("  [VERILATOR BENCH %dx] %llu cycles in %.2f ms -> %.1f kCycles/sec (%.3f MHz sim)\n",
                iters, static_cast<unsigned long long>(total_cycles), bms, bkcps, bkcps / 1000.0);
    return 0;
  }
  int fails = 0;
  fails += run_suite(1);
  fails += run_suite(50);
  if (fails == 0) {
    std::printf("\n=== ALL %d/%d PIPED TILE CORE RUNS (%d KERNELS x {1-CYC, 50-CYC DRAM}) PASSED BIT-FOR-BIT! ===\n",
                kNumV2Tests * 2, kNumV2Tests * 2, kNumV2Tests);
  }
  return fails ? 1 : 0;
}
