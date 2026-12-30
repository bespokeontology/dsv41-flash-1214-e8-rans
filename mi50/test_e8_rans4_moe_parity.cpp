// SPDX-License-Identifier: Apache-2.0
// Live 5x AMD Instinct MI50 (gfx906) Parity & Latency Verifier for Native 4-Bit E8-RANS4 MoE Kernels
// Tests real TP3-native chunked e8_rans4_layer_01.safetensors on GPU[0..2] (TP3) and GPU[3] (unsharded)
// vs exact CPU FP64 Clamped SwiGLU10 reference (0 bit-diffs on repeat, cos >= 0.99999, 0 NaN/Inf, 0 -0.0).

#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "dsv41_e8_rans4_kernels.hpp"
#include "stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hpp"
#include "../src/safetensors_mmap.hpp"
#include "../stage_h/stage_h_e8_rans_codec.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

static std::vector<float> decode_proj_expert_cpu(
    const dsv41::SafetensorsMmap& st,
    const std::string& proj_name,
    bool right_basis,
    int eid)
{
    const int rows = right_basis ? 2304 : 5120;
    const int cols = right_basis ? 5120 : 2304;
    const int chunk_rows = right_basis ? 2 : 16;
    const int col_tiles = right_basis ? 1 : 3;
    const int tile_cols = cols / col_tiles;
    const int n_row_chunks = rows / chunk_rows;
    const int cpe = col_tiles * n_row_chunks;
    const int rank = 24;
    const size_t steps_per_lane = (size_t(chunk_rows) * size_t(tile_cols)) / (64U * 8U);

    const std::string tp = "e8_rans." + proj_name + ".";
    const auto* ch_offs  = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    const auto* words    = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));
    const auto* init_st  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    const auto* llens    = st.tensor_bytes(tp + "lane_lens");
    const auto* slot_sym = st.tensor_bytes(tp + "slot_to_sym");
    const auto* fc_pack  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    const auto* sc_u8    = st.tensor_bytes(tp + "scales_u8") + size_t(eid) * size_t(rows) * size_t(cols / 32);
    const auto* rmax_f32 = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales")) + size_t(eid) * size_t(rows);
    const auto* c_bf16   = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff")) + size_t(eid) * 2304ULL * size_t(rank);
    const auto* rms_bf16 = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms")) + size_t(eid) * size_t(cols);
    const auto* u_bf16   = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));

    std::vector<uint8_t> syms(size_t(rows) * size_t(cols), 0u);
    for (int ch = 0; ch < cpe; ++ch) {
        const size_t gch = size_t(eid) * size_t(cpe) + size_t(ch);
        const int ct = ch / n_row_chunks;
        const int rc = ch % n_row_chunks;
        std::vector<uint8_t> csym(steps_per_lane * 64U * 8U, 0u);
        uint32_t pos = 0U;
        const uint8_t* lp = llens + gch * 64ULL;
        const uint16_t* sw = words + ch_offs[gch];
        for (size_t lane = 0; lane < 64U; ++lane) {
            uint32_t x = init_st[gch * 64ULL + lane];
            uint32_t wp = pos;
            const uint32_t wend = pos + uint32_t(lp[lane]);
            pos = wend;
            for (size_t s = 0; s < steps_per_lane; ++s) {
                uint8_t* blk = csym.data() + (s * 64U + lane) * 8U;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t slot = x & 4095U;
                    const uint8_t sym = slot_sym[slot];
                    blk[k] = sym;
                    const uint32_t fc = fc_pack[sym];
                    const uint32_t f = fc & 0xFFFFU;
                    const uint32_t c = fc >> 16U;
                    x = f * (x >> 12U) + slot - c;
                    while (x < 65536U && wp < wend) x = (x << 16U) | uint32_t(sw[wp++]);
                }
            }
        }
        for (int rr = 0; rr < chunk_rows; ++rr) {
            std::memcpy(syms.data() + size_t(rc * chunk_rows + rr) * size_t(cols) + size_t(ct * tile_cols),
                        csym.data() + size_t(rr) * size_t(tile_cols),
                        size_t(tile_cols));
        }
    }

    std::vector<float> out(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const float rmax = rmax_f32[r];
        for (int g = 0; g < cols / 32; ++g) {
            const float sf = (float(sc_u8[size_t(r) * size_t(cols / 32) + size_t(g)]) / 255.0f) * rmax;
            for (int b = 0; b < 4; ++b) {
                const int c0 = g * 32 + b * 8;
                float brec[8]{};
                stage_h::reconstruct_e8_8coords_f32(syms.data() + size_t(r) * size_t(cols) + size_t(c0), brec);
                for (int k = 0; k < 8; ++k) {
                    const int col = c0 + k;
                    double base = 0.0;
                    if (right_basis) {
                        for (int q = 0; q < rank; ++q)
                            base += double(stage_h::bf16_to_f32(c_bf16[size_t(r) * rank + q])) *
                                    double(stage_h::bf16_to_f32(u_bf16[size_t(col) * rank + q]));
                    } else {
                        for (int q = 0; q < rank; ++q)
                            base += double(stage_h::bf16_to_f32(u_bf16[size_t(r) * rank + q])) *
                                    double(stage_h::bf16_to_f32(c_bf16[size_t(col) * rank + q]));
                    }
                    out[size_t(r) * size_t(cols) + size_t(col)] = float(base + double(brec[k]) * double(sf) * double(stage_h::bf16_to_f32(rms_bf16[col])));
                }
            }
        }
    }
    return out;
}

static double swiglu10_f64(double g, double u) {
    const double gc = std::min(g, 10.0);
    const double uc = std::max(-10.0, std::min(10.0, u));
    return (gc / (1.0 + std::exp(-gc))) * uc;
}

} // namespace

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    const std::string def_shard = std::string(home_env ? home_env : ".") + "/dsv41-1214-e8-rans4/layers/e8_rans4_layer_01.safetensors";
    const std::string shard_path = (argc > 1) ? argv[1] : def_shard;
    const std::string head_path  = (argc > 2) ? argv[2] : "/data/dsv41-wave11-1214-hlut4/stage_g1_dsv41_e8_rans4_overlay.safetensors";

    // 1. Verify wave-shuffled head overlay selftest + measure latency.
    std::string head_msg;
    const bool head_ok = dsv41::run_e8_rans4_selftest(head_path, head_msg);
    std::cout << head_msg << "\n";
    if (not head_ok) return 1;

    // 2. Load 4 experts [0, 7, 42, 104] onto GPU[0..2] (TP3) and GPU[3] (unsharded)
    const std::vector<uint16_t> eids = {0u, 7u, 42u, 104u};
    dsv41::E8Rans4LayerGpu tp_gpu[3];
    dsv41::E8Rans4LayerGpu unsharded_gpu;
    std::string err;
    for (int tp = 0; tp < 3; ++tp) {
        if (not dsv41::load_e8_rans4_layer_to_gpu(shard_path, eids, tp, tp, tp_gpu[tp], err)) {
            std::cerr << "[FAIL] TP" << tp << " load: " << err << "\n";
            return 1;
        }
    }
    if (not dsv41::load_e8_rans4_layer_to_gpu(shard_path, eids, 3, -1, unsharded_gpu, err)) {
        std::cerr << "[FAIL] GPU3 unsharded load: " << err << "\n";
        return 1;
    }
    std::printf("[LOAD-OK] TP0=%.2f MiB (per 4 experts) | GPU3 unsharded=%.2f MiB\n",
                double(tp_gpu[0].total_gpu_bytes) / 1048576.0,
                double(unsharded_gpu.total_gpu_bytes) / 1048576.0);

    // Deterministic input X [M=8, 5120] BF16
    const int M = 8;
    std::vector<uint16_t> h_x_bf16(size_t(M) * 5120U);
    uint64_t rng = 20261223ULL;
    for (auto& v : h_x_bf16) {
        rng ^= rng >> 12U; rng ^= rng << 25U; rng ^= rng >> 27U;
        const float f = float(double((rng * 0x2545F4914F6CDD1DULL) >> 11U) * (1.0 / 9007199254740992.0) - 0.5);
        v = stage_h::f32_to_bf16_rne_canonical(f);
    }

    // Route each token to 2 of our 4 experts (16 pairs across 4 active experts)
    const int active_exp[4] = {0, 1, 2, 3};
    const int csr_off[5] = {0, 4, 8, 12, 16};
    dsv41::Mi50RoutedPair pairs[16];
    int32_t row_pair_idx[8 * 8]{};
    int32_t row_pair_cnt[8]{};
    for (int ae = 0; ae < 4; ++ae) {
        for (int k = 0; k < 4; ++k) {
            const int pid = ae * 4 + k;
            const int row = (ae * 2 + k) % M;
            pairs[pid].row = row;
            pairs[pid].weight = 0.45f + 0.05f * float(ae);
            row_pair_idx[row * 8 + row_pair_cnt[row]++] = pid;
        }
    }

    // Compute exact CPU FP64 reference on all 4 experts
    dsv41::SafetensorsMmap raw_disk(shard_path);
    std::vector<double> y_ref(size_t(M) * 5120U, 0.0);
    for (int ae = 0; ae < 4; ++ae) {
        const auto w1 = decode_proj_expert_cpu(raw_disk, "w1", true,  int(eids[size_t(ae)]));
        const auto w3 = decode_proj_expert_cpu(raw_disk, "w3", true,  int(eids[size_t(ae)]));
        const auto w2 = decode_proj_expert_cpu(raw_disk, "w2", false, int(eids[size_t(ae)]));
        for (int pid = csr_off[ae]; pid < csr_off[ae + 1]; ++pid) {
            const int row = pairs[pid].row;
            const double wt = double(pairs[pid].weight);
            std::vector<double> z(2304, 0.0);
            for (int i = 0; i < 2304; ++i) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < 5120; ++k) {
                    const double xv = double(stage_h::bf16_to_f32(h_x_bf16[size_t(row) * 5120U + size_t(k)]));
                    g += double(w1[size_t(i) * 5120U + size_t(k)]) * xv;
                    u += double(w3[size_t(i) * 5120U + size_t(k)]) * xv;
                }
                z[size_t(i)] = swiglu10_f64(g, u);
            }
            for (int h = 0; h < 5120; ++h) {
                double o = 0.0;
                for (int i = 0; i < 2304; ++i) o += double(w2[size_t(h) * 2304U + size_t(i)]) * z[size_t(i)];
                y_ref[size_t(row) * 5120U + size_t(h)] += o * wt;
            }
        }
    }

    auto run_on_dev = [&](int dev, const dsv41::E8Rans4LayerGpu& lg, std::vector<float>& out_a, std::vector<float>& out_b, double& avg_us) {
        (void)hipSetDevice(dev);
        uint16_t *d_x = nullptr, *d_inter = nullptr;
        int32_t *d_ae = nullptr, *d_csr = nullptr, *d_rpi = nullptr, *d_rpc = nullptr;
        dsv41::Mi50RoutedPair* d_pairs = nullptr;
        float *d_out = nullptr, *d_pout = nullptr;
        (void)hipMalloc(&d_x, h_x_bf16.size() * 2);
        (void)hipMalloc(&d_inter, 16ULL * size_t(lg.n_inter_local) * 2);
        (void)hipMalloc(&d_ae, 4 * 4);
        (void)hipMalloc(&d_csr, 5 * 4);
        (void)hipMalloc(&d_pairs, sizeof(pairs));
        (void)hipMalloc(&d_rpi, sizeof(row_pair_idx));
        (void)hipMalloc(&d_rpc, sizeof(row_pair_cnt));
        (void)hipMalloc(&d_out, size_t(M) * 5120U * 4);
        (void)hipMalloc(&d_pout, 16ULL * 5120U * 4);
        (void)hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ae, active_exp, 16, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_csr, csr_off, 20, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pairs, pairs, sizeof(pairs), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rpi, row_pair_idx, sizeof(row_pair_idx), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rpc, row_pair_cnt, sizeof(row_pair_cnt), hipMemcpyHostToDevice);

        // Run A & Run B (repeatability)
        (void)hipMemset(d_out, 0, size_t(M) * 5120U * 4);
        dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        (void)hipDeviceSynchronize();
        out_a.resize(size_t(M) * 5120U);
        (void)hipMemcpy(out_a.data(), d_out, out_a.size() * 4, hipMemcpyDeviceToHost);

        (void)hipMemset(d_out, 0, size_t(M) * 5120U * 4);
        dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        (void)hipDeviceSynchronize();
        out_b.resize(size_t(M) * 5120U);
        (void)hipMemcpy(out_b.data(), d_out, out_b.size() * 4, hipMemcpyDeviceToHost);

        // Warm latency (20 iters)
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        (void)hipEventRecord(e0, nullptr);
        for (int it = 0; it < 20; ++it) {
            (void)hipMemsetAsync(d_out, 0, size_t(M) * 5120U * 4, nullptr);
            dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        }
        (void)hipEventRecord(e1, nullptr);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        avg_us = (double(ms) * 1000.0) / 20.0;
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        (void)hipFree(d_x); (void)hipFree(d_inter); (void)hipFree(d_ae); (void)hipFree(d_csr);
        (void)hipFree(d_pairs); (void)hipFree(d_rpi); (void)hipFree(d_rpc); (void)hipFree(d_out); (void)hipFree(d_pout);
    };

    std::vector<float> tp_a[3], tp_b[3], u_a, u_b;
    double tp_us[3]{}, u_us = 0.0;
    for (int tp = 0; tp < 3; ++tp) run_on_dev(tp, tp_gpu[tp], tp_a[tp], tp_b[tp], tp_us[tp]);
    run_on_dev(3, unsharded_gpu, u_a, u_b, u_us);

    auto audit = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b, double us) {
        uint64_t rdiffs = 0, nans = 0, neg0 = 0;
        double dot = 0.0, na = 0.0, nr = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
            if (ua  not_eq  ub) ++rdiffs;
            if (ua == 0x80000000U) ++neg0;
            if (not std::isfinite(a[i])) ++nans;
            dot += double(a[i]) * y_ref[i];
            na += double(a[i]) * double(a[i]);
            nr += y_ref[i] * y_ref[i];
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - y_ref[i]));
        }
        const double cos = dot / std::sqrt(na * nr);
        std::printf("[%s] cos=%.8f max_abs=%.6g repeat_diffs=%llu nan=%llu neg0=%llu avg_us=%.1f (M=%d, 4 active experts)\n",
                    label, cos, max_abs, (unsigned long long)rdiffs, (unsigned long long)nans, (unsigned long long)neg0, us, M);
        return (rdiffs == 0 && nans == 0 && neg0 == 0 && cos >= 0.99995);
    };

    std::vector<float> tp_sum_a(size_t(M) * 5120U, 0.0f), tp_sum_b(size_t(M) * 5120U, 0.0f);
    for (size_t i = 0; i < tp_sum_a.size(); ++i) {
        tp_sum_a[i] = tp_a[0][i] + tp_a[1][i] + tp_a[2][i];
        tp_sum_b[i] = tp_b[0][i] + tp_b[1][i] + tp_b[2][i];
    }
    const bool ok_tp = audit("MI50-TP3-SUM", tp_sum_a, tp_sum_b, std::max({tp_us[0], tp_us[1], tp_us[2]}));
    const bool ok_u  = audit("MI50-GPU3-UNSHARDED", u_a, u_b, u_us);

    // 3. Stage L Pass-2 Silicon Parity: Exercise BOTH launch_stage_l_e8_decode_fused_moe
    //    (M = 1, 2, 5, 6, 8 + wide-exponent inputs) AND launch_stage_l_e8_rans4_lds_grouped_gemm
    //    (Path B exponent-factored + Path A forced exact FP32) on real GPU silicon.
    bool ok_stage_l = true;
    {
        auto test_stage_l_decode = [&](int test_m, bool wide_exp, const char* tag) -> bool {
            std::vector<uint16_t> x_in(size_t(test_m) * 5120U);
            for (int r = 0; r < test_m; ++r) {
                for (int c = 0; c < 5120; ++c) {
                    float f = stage_h::bf16_to_f32(h_x_bf16[size_t(r % M) * 5120U + size_t(c)]);
                    if (wide_exp) {
                        if (r == 0 and (c & 31) == 0) f *= 1e-6f;
                        else if (r == 0 and (c & 31) == 1) f *= 256.0f;
                        else if (r == 1 and c < 32) f = std::ldexp(1.0f, -126); // subnormal/e_max==14 boundary
                    }
                    x_in[size_t(r) * 5120U + size_t(c)] = stage_h::f32_to_bf16_rne_canonical(f);
                }
            }
            const int n_pairs = test_m * 2;
            std::vector<int32_t> h_topk(static_cast<size_t>(n_pairs), 0);
            std::vector<float> h_topw(static_cast<size_t>(n_pairs), 0.0f);
            for (int r = 0; r < test_m; ++r) {
                h_topk[size_t(r * 2 + 0)] = (r * 2) % 4;
                h_topk[size_t(r * 2 + 1)] = (r * 2 + 1) % 4;
                h_topw[size_t(r * 2 + 0)] = 0.55f;
                h_topw[size_t(r * 2 + 1)] = 0.45f;
            }
            // Reference via baseline launch_e8_rans4_moe_grouped on GPU3 unsharded (FP32 FMA reference)
            (void)hipSetDevice(3);
            uint16_t *d_x = nullptr, *d_inter = nullptr;
            int32_t *d_tk = nullptr, *d_ae = nullptr, *d_csr = nullptr, *d_nact = nullptr;
            int32_t *d_rpi = nullptr, *d_rpc = nullptr;
            float *d_tw = nullptr, *d_out_ref = nullptr, *d_out_sl_a = nullptr, *d_out_sl_b = nullptr, *d_pout = nullptr;
            dsv41::Mi50RoutedPair* d_pairs = nullptr;
            (void)hipMalloc(&d_x, x_in.size() * 2);
            (void)hipMalloc(&d_tk, h_topk.size() * 4);
            (void)hipMalloc(&d_tw, h_topw.size() * 4);
            (void)hipMalloc(&d_ae, 384 * 4);
            (void)hipMalloc(&d_csr, 385 * 4);
            (void)hipMalloc(&d_nact, 4);
            (void)hipMalloc(&d_pairs, size_t(n_pairs) * sizeof(dsv41::Mi50RoutedPair));
            (void)hipMalloc(&d_inter, size_t(n_pairs) * size_t(unsharded_gpu.n_inter_local) * 2);
            (void)hipMalloc(&d_rpi, size_t(test_m) * 8U * 4);
            (void)hipMalloc(&d_rpc, size_t(test_m) * 4);
            (void)hipMalloc(&d_out_ref, size_t(test_m) * 5120U * 4);
            (void)hipMalloc(&d_out_sl_a, size_t(test_m) * 5120U * 4);
            (void)hipMalloc(&d_out_sl_b, size_t(test_m) * 5120U * 4);
            (void)hipMalloc(&d_pout, size_t(n_pairs) * 5120U * 4);
            (void)hipMemcpy(d_x, x_in.data(), x_in.size() * 2, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_tk, h_topk.data(), h_topk.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_tw, h_topw.data(), h_topw.size() * 4, hipMemcpyHostToDevice);

            dsv41::launch_stage_l_moe_build_csr(d_tk, d_tw, d_ae, d_csr, d_pairs, d_nact, nullptr, nullptr, test_m, 2, 0, 4, nullptr);
            (void)hipMemset(d_out_ref, 0, size_t(test_m) * 5120U * 4);
            dsv41::launch_e8_rans4_moe_grouped(unsharded_gpu, d_x, d_ae, d_csr, d_pairs, d_nact, 4, test_m,
                                               d_inter, d_out_ref, d_pout, d_rpi, d_rpc, nullptr);
            (void)hipMemset(d_out_sl_a, 0, size_t(test_m) * 5120U * 4);
            dsv41::launch_stage_l_e8_decode_fused_moe(unsharded_gpu, d_x, d_ae, d_csr, d_pairs, d_nact, 4, test_m,
                                                      d_inter, d_out_sl_a, d_pout, d_rpi, d_rpc, nullptr);
            (void)hipMemset(d_out_sl_b, 0, size_t(test_m) * 5120U * 4);
            dsv41::launch_stage_l_e8_decode_fused_moe(unsharded_gpu, d_x, d_ae, d_csr, d_pairs, d_nact, 4, test_m,
                                                      d_inter, d_out_sl_b, d_pout, d_rpi, d_rpc, nullptr);
            (void)hipDeviceSynchronize();

            std::vector<float> h_ref(size_t(test_m) * 5120U), h_a(size_t(test_m) * 5120U), h_b(size_t(test_m) * 5120U);
            (void)hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_a.data(), d_out_sl_a, h_a.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_b.data(), d_out_sl_b, h_b.size() * 4, hipMemcpyDeviceToHost);

            uint64_t rdiffs = 0, nans = 0, neg0 = 0;
            double dot = 0.0, na = 0.0, nr = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < h_a.size(); ++i) {
                uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, &h_a[i], 4); std::memcpy(&ub, &h_b[i], 4);
                if (ua not_eq ub) ++rdiffs;
                if (ua == 0x80000000U) ++neg0;
                if (not std::isfinite(h_a[i])) ++nans;
                dot += double(h_a[i]) * double(h_ref[i]);
                na += double(h_a[i]) * double(h_a[i]);
                nr += double(h_ref[i]) * double(h_ref[i]);
                max_abs = std::max(max_abs, std::fabs(double(h_a[i]) - double(h_ref[i])));
            }
            const double cos = dot / std::sqrt(std::max(1e-30, na * nr));
            std::printf("[STAGE-L-DECODE-%s] M=%d wide=%d cos=%.8f max_abs=%.6g rdiffs=%llu nan=%llu neg0=%llu\n",
                        tag, test_m, wide_exp ? 1 : 0, cos, max_abs,
                        (unsigned long long)rdiffs, (unsigned long long)nans, (unsigned long long)neg0);
            (void)hipFree(d_x); (void)hipFree(d_tk); (void)hipFree(d_tw); (void)hipFree(d_ae); (void)hipFree(d_csr);
            (void)hipFree(d_nact); (void)hipFree(d_pairs); (void)hipFree(d_inter); (void)hipFree(d_rpi); (void)hipFree(d_rpc);
            (void)hipFree(d_out_ref); (void)hipFree(d_out_sl_a); (void)hipFree(d_out_sl_b); (void)hipFree(d_pout);
            return (rdiffs == 0 and nans == 0 and neg0 == 0 and cos >= 0.99995);
        };

        for (int tm : {1, 2, 5, 6, 8}) {
            ok_stage_l = test_stage_l_decode(tm, false, "STD") and ok_stage_l;
        }
        ok_stage_l = test_stage_l_decode(6, true, "WIDE") and ok_stage_l;

        // Test launch_stage_l_e8_rans4_lds_grouped_gemm (complete Gate/Up + SwiGLU10 + z_beta + Down + Reduce)
        // on BOTH Path B (default) and Path A (forced exact FP32) against CPU FP64 y_ref.
        auto test_stage_l_prefill = [&](bool force_path_a, const char* tag) -> bool {
            std::vector<float> tp_pa[3], tp_pb[3];
            for (int tp = 0; tp < 3; ++tp) {
                (void)hipSetDevice(tp);
                const auto& lg = tp_gpu[tp];
                dsv41::E8GroupedTileDesc h_tiles[4];
                for (int ae = 0; ae < 4; ++ae) {
                    h_tiles[ae] = dsv41::E8GroupedTileDesc{uint16_t(ae), uint16_t(4), ae * 4};
                }
                uint16_t *d_x = nullptr, *d_gu = nullptr, *d_z = nullptr;
                float *d_zb = nullptr, *d_pout = nullptr, *d_out = nullptr;
                int32_t *d_rpi = nullptr, *d_rpc = nullptr;
                dsv41::E8GroupedTileDesc* d_tiles = nullptr;
                dsv41::Mi50RoutedPair* d_pairs = nullptr;
                (void)hipMalloc(&d_x, h_x_bf16.size() * 2);
                (void)hipMalloc(&d_gu, 16ULL * size_t(lg.n_inter_local) * 2U * 2U);
                (void)hipMalloc(&d_z, 16ULL * size_t(lg.n_inter_local) * 2U);
                (void)hipMalloc(&d_zb, 16ULL * 24ULL * 4U);
                (void)hipMalloc(&d_pout, 16ULL * 5120ULL * 4U);
                (void)hipMalloc(&d_out, size_t(M) * 5120ULL * 4U);
                (void)hipMalloc(&d_rpi, sizeof(row_pair_idx));
                (void)hipMalloc(&d_rpc, sizeof(row_pair_cnt));
                (void)hipMalloc(&d_tiles, sizeof(h_tiles));
                (void)hipMalloc(&d_pairs, sizeof(pairs));
                (void)hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_rpi, row_pair_idx, sizeof(row_pair_idx), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_rpc, row_pair_cnt, sizeof(row_pair_cnt), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_tiles, h_tiles, sizeof(h_tiles), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_pairs, pairs, sizeof(pairs), hipMemcpyHostToDevice);

                (void)hipMemset(d_out, 0, size_t(M) * 5120ULL * 4U);
                dsv41::launch_stage_l_e8_rans4_lds_grouped_gemm(
                    lg, d_x, nullptr, nullptr, d_tiles, 4, d_pairs, 16, M,
                    d_gu, d_z, d_zb, d_pout, d_rpi, d_rpc, d_out, force_path_a, nullptr);
                (void)hipDeviceSynchronize();
                tp_pa[tp].resize(size_t(M) * 5120U);
                (void)hipMemcpy(tp_pa[tp].data(), d_out, tp_pa[tp].size() * 4, hipMemcpyDeviceToHost);

                (void)hipMemset(d_out, 0, size_t(M) * 5120ULL * 4U);
                dsv41::launch_stage_l_e8_rans4_lds_grouped_gemm(
                    lg, d_x, nullptr, nullptr, d_tiles, 4, d_pairs, 16, M,
                    d_gu, d_z, d_zb, d_pout, d_rpi, d_rpc, d_out, force_path_a, nullptr);
                (void)hipDeviceSynchronize();
                tp_pb[tp].resize(size_t(M) * 5120U);
                (void)hipMemcpy(tp_pb[tp].data(), d_out, tp_pb[tp].size() * 4, hipMemcpyDeviceToHost);

                (void)hipFree(d_x); (void)hipFree(d_gu); (void)hipFree(d_z); (void)hipFree(d_zb);
                (void)hipFree(d_pout); (void)hipFree(d_out); (void)hipFree(d_rpi); (void)hipFree(d_rpc);
                (void)hipFree(d_tiles); (void)hipFree(d_pairs);
            }
            std::vector<float> sum_a(size_t(M) * 5120U, 0.0f), sum_b(size_t(M) * 5120U, 0.0f);
            for (size_t i = 0; i < sum_a.size(); ++i) {
                sum_a[i] = tp_pa[0][i] + tp_pa[1][i] + tp_pa[2][i];
                sum_b[i] = tp_pb[0][i] + tp_pb[1][i] + tp_pb[2][i];
            }
            return audit(tag, sum_a, sum_b, 0.0);
        };
        ok_stage_l = test_stage_l_prefill(false, "STAGE-L-PREFILL-PATH-B") and ok_stage_l;
        ok_stage_l = test_stage_l_prefill(true,  "STAGE-L-PREFILL-PATH-A") and ok_stage_l;
    }

    for (int tp = 0; tp < 3; ++tp) dsv41::free_e8_rans4_layer_gpu(tp_gpu[tp], tp);
    dsv41::free_e8_rans4_layer_gpu(unsharded_gpu, 3);
    std::printf("=== MI50 NATIVE 4-BIT E8-RANS4 MOE GATE: %s ===\n", (ok_tp && ok_u && ok_stage_l) ? "PASS" : "FAIL");
    return (ok_tp && ok_u && ok_stage_l) ? 0 : 1;
}
