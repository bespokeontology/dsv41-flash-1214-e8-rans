// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 Pass 5 Live gfx906 GPU Parity Verifier:
//   1. k_wave15_engram_rans4_unpack_bf16 (6.125 KiB LDS 4-lane rANS4) vs CPU rans4_decode_packet_f32
//      on real transcoded DS41EGR4 Engram rows (cos >= 0.999999, 0 gt1ulp, 0 -0.0f, 0 NaN/Inf).
//   2. k_wave15_tree_rep_pen_and_argmax + k_wave15_tree_softmax_compact
//      vs CPU exact O(1) bitset rep_pen + FP64 softmax reference
//      across M=16 tree rows x 43,104 vocab shard (0 argmax diffs, max_rel_sum_err < 1e-6).
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#include "dsv41_all_quant_spine_ckv.hpp"
#include "dsv41_engram_e8_rans4_format.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint16_t out = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
    if ((out & 0x7FFFu) == 0u) return 0u;
    return out;
}

bool check_hip(hipError_t e, const char* what) {
    if (e not_eq hipSuccess) {
        std::fprintf(stderr, "[GPU-PARITY] HIP error at %s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string shard_path = "engram/l01/engram_l01_e8_rans4_blk_0.bin";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shard" and i + 1 < argc) shard_path = argv[++i];
    }
    if (not check_hip(hipSetDevice(0), "hipSetDevice(0)")) return 1;
    hipStream_t stream = nullptr;
    if (not check_hip(hipStreamCreate(&stream), "hipStreamCreate")) return 1;

    // -------------------------------------------------------------------------
    // Test 1: k_wave15_engram_rans4_unpack_bf16 on real DS41EGR4 shard rows
    // -------------------------------------------------------------------------
    std::ifstream ifs(shard_path, std::ios::binary);
    if (not ifs.good()) {
        std::fprintf(stderr, "[GPU-PARITY] FAIL: cannot open %s\n", shard_path.c_str());
        return 1;
    }
    dsv41::EngramE8Rans4Header hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (not dsv41::is_valid_engram_rans4_header(hdr)) {
        std::fprintf(stderr, "[GPU-PARITY] FAIL: invalid DS41EGR4 header\n");
        return 1;
    }
    std::vector<dsv41::EngramRans4HeadMeta> all_meta(24);
    ifs.seekg(static_cast<std::streamoff>(hdr.head_meta_off));
    ifs.read(reinterpret_cast<char*>(all_meta.data()), static_cast<std::streamsize>(24u * sizeof(dsv41::EngramRans4HeadMeta)));

    constexpr int kM = 16;
    constexpr int kHeadsPerRank = 8;
    constexpr int kHeadDim = 256;
    constexpr int kOutCols = kHeadsPerRank * kHeadDim;  // 2048
    std::vector<uint8_t> h_pkts(static_cast<size_t>(kM * kHeadsPerRank) * dsv41::kEngramRans4MaxRowBytes, 0u);
    std::vector<uint32_t> h_plens(static_cast<size_t>(kM * kHeadsPerRank), 0u);

    for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kHeadsPerRank; ++h) {
            // Pick a row inside head h's range that lies within shard 0 [0, hdr.shard_num_rows)
            const uint64_t h_off = hdr.head_offsets[h];
            const uint64_t h_end = std::min(h_off + hdr.head_primes[h], hdr.shard_num_rows);
            const uint64_t lr = (h_off < h_end)
                                    ? (h_off + (static_cast<uint64_t>(m * 99991 + h * 131 + 17) % (h_end - h_off)))
                                    : (static_cast<uint64_t>(m * 99991 + h * 131 + 17) % hdr.shard_num_rows);
            const uint64_t pg = lr >> 6ULL;
            uint64_t p_off0 = 0ULL, p_off1 = 0ULL;
            uint16_t pref0 = 0u, pref1 = 0u;
            ifs.seekg(static_cast<std::streamoff>(hdr.page64_base_off + pg * sizeof(uint64_t)));
            ifs.read(reinterpret_cast<char*>(&p_off0), sizeof(uint64_t));
            ifs.read(reinterpret_cast<char*>(&p_off1), sizeof(uint64_t));
            ifs.seekg(static_cast<std::streamoff>(hdr.prefix_u16_off + lr * sizeof(uint16_t)));
            ifs.read(reinterpret_cast<char*>(&pref0), sizeof(uint16_t));
            const uint64_t off0 = p_off0 + static_cast<uint64_t>(pref0);
            uint64_t off1 = p_off1;
            if ((lr & 63ULL) not_eq 63ULL and (lr + 1ULL) < hdr.shard_num_rows) {
                ifs.read(reinterpret_cast<char*>(&pref1), sizeof(uint16_t));
                off1 = p_off0 + static_cast<uint64_t>(pref1);
            }
            if (off1 < off0) {
                std::fprintf(stderr, "[GPU-PARITY] FAIL: non-monotonic page offsets\n");
                return 1;
            }
            const uint64_t plen = off1 - off0;
            if (plen < 16ULL or plen > static_cast<uint64_t>(dsv41::kEngramRans4MaxRowBytes) or
                off0 > hdr.payload_total_bytes or plen > hdr.payload_total_bytes - off0) {
                std::fprintf(stderr, "[GPU-PARITY] FAIL: row plen=%llu out of bounds\n",
                             static_cast<unsigned long long>(plen));
                return 1;
            }
            uint8_t* dst = h_pkts.data() + static_cast<size_t>(m * kHeadsPerRank + h) * dsv41::kEngramRans4MaxRowBytes;
            h_plens[static_cast<size_t>(m * kHeadsPerRank + h)] = static_cast<uint32_t>(plen);
            ifs.seekg(static_cast<std::streamoff>(hdr.payload_base_off + off0));
            if (not ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(plen))) {
                std::fprintf(stderr, "[GPU-PARITY] FAIL: short read for row m=%d h=%d\n", m, h);
                return 1;
            }
        }
    }

    uint8_t* d_in = nullptr;
    dsv41::EngramRans4HeadMeta* d_meta = nullptr;
    uint16_t* d_out = nullptr;
    const size_t out_elems = static_cast<size_t>(kM) * static_cast<size_t>(kOutCols);
    if (not check_hip(hipMalloc(&d_in, h_pkts.size()), "hipMalloc d_in")) return 1;
    if (not check_hip(hipMalloc(&d_meta, 8u * sizeof(dsv41::EngramRans4HeadMeta)), "hipMalloc d_meta")) return 1;
    if (not check_hip(hipMalloc(&d_out, out_elems * sizeof(uint16_t)), "hipMalloc d_out")) return 1;
    if (not check_hip(hipMemcpy(d_in, h_pkts.data(), h_pkts.size(), hipMemcpyHostToDevice), "H2D in")) return 1;
    if (not check_hip(hipMemcpy(d_meta, all_meta.data(), 8u * sizeof(dsv41::EngramRans4HeadMeta), hipMemcpyHostToDevice), "H2D meta")) return 1;

    dsv41::launch_wave15_engram_rans4_unpack_bf16(d_in, d_meta, d_out, kM, stream);
    if (not check_hip(hipStreamSynchronize(stream), "sync unpack")) return 1;

    std::vector<uint16_t> h_gpu_bf16(out_elems, 0u);
    if (not check_hip(hipMemcpy(h_gpu_bf16.data(), d_out, out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H out")) return 1;

    int neg0_cnt = 0;
    int nonfin_cnt = 0;
    int bit_diffs = 0;
    double dot = 0.0, n_ref = 0.0, n_gpu = 0.0, max_abs = 0.0;
    float cpu_head[kHeadDim];
    for (int m = 0; m < kM; ++m) {
        for (int h = 0; h < kHeadsPerRank; ++h) {
            const uint8_t* pkt = h_pkts.data() + static_cast<size_t>(m * kHeadsPerRank + h) * dsv41::kEngramRans4MaxRowBytes;
            const size_t row_idx = static_cast<size_t>(m * kHeadsPerRank + h);
            if (not dsv41::rans4_decode_packet_f32(pkt, static_cast<size_t>(h_plens[row_idx]),
                                                   all_meta[static_cast<size_t>(h)], cpu_head)) {
                std::fprintf(stderr, "[GPU-PARITY] FAIL: CPU decode rejected row m=%d h=%d plen=%u\n",
                             m, h, h_plens[row_idx]);
                return 1;
            }
            for (int c = 0; c < kHeadDim; ++c) {
                const uint16_t gb = h_gpu_bf16[static_cast<size_t>(m * kOutCols + h * kHeadDim + c)];
                if (gb == 0x8000u) ++neg0_cnt;
                const float gf = bf16_to_f32(gb);
                if (not std::isfinite(gf)) ++nonfin_cnt;
                const uint16_t cb = f32_to_bf16_rne(cpu_head[c]);
                const float cf = bf16_to_f32(cb);
                if (gb not_eq cb) {
                    const int ulp = std::abs(static_cast<int>(gb) - static_cast<int>(cb));
                    if (ulp > 1) ++bit_diffs;
                }
                dot += static_cast<double>(cf) * static_cast<double>(gf);
                n_ref += static_cast<double>(cf) * static_cast<double>(cf);
                n_gpu += static_cast<double>(gf) * static_cast<double>(gf);
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(cf) - static_cast<double>(gf)));
            }
        }
    }
    const double cos1 = dot / std::sqrt(std::max(1e-30, n_ref * n_gpu));
    std::printf("[GPU-PARITY-1] engram_rans4_unpack_bf16: M=%d elems=%zu cos=%.9f max_abs=%.6e gt1ulp=%d neg0=%d nonfin=%d\n",
                kM, out_elems, cos1, max_abs, bit_diffs, neg0_cnt, nonfin_cnt);

    // -------------------------------------------------------------------------
    // Test 2: k_wave15_tree_rep_pen_and_argmax + k_wave15_tree_softmax_compact
    // -------------------------------------------------------------------------
    constexpr int kVocabRows = 43104;
    constexpr int kVocabOff = 43104;
    constexpr int kBitWords = 4040;
    constexpr int kMaxCands = 1024;
    constexpr float kRepPen = 1.15f;
    constexpr float kTemp = 0.8f;
    constexpr float kInvTemp = 1.0f / kTemp;

    std::vector<float> h_logits(static_cast<size_t>(kM) * static_cast<size_t>(kVocabRows), 0.0f);
    std::vector<uint32_t> h_bits(kBitWords, 0u);
    std::vector<int32_t> h_anc(static_cast<size_t>(kM) * 16u, -1);
    std::vector<uint8_t> h_anc_len(kM, 0u);

    uint64_t rng = 0x517CC1B727220A95ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    };
    for (int i = 0; i < 600; ++i) {
        const int tok = kVocabOff + static_cast<int>(next_u32() % static_cast<uint32_t>(kVocabRows));
        h_bits[static_cast<size_t>(tok >> 5)] |= (1u << (tok & 31));
    }
    for (int m = 0; m < kM; ++m) {
        h_anc_len[static_cast<size_t>(m)] = static_cast<uint8_t>(m % 6);
        for (int a = 0; a < h_anc_len[static_cast<size_t>(m)]; ++a) {
            h_anc[static_cast<size_t>(m * 16 + a)] =
                kVocabOff + static_cast<int>(next_u32() % static_cast<uint32_t>(kVocabRows));
        }
        float* row = h_logits.data() + static_cast<size_t>(m) * static_cast<size_t>(kVocabRows);
        for (int v = 0; v < kVocabRows; ++v) {
            row[v] = -14.0f + 10.0f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
        }
        for (int p = 0; p < 8; ++p) {
            const int idx = static_cast<int>(next_u32() % static_cast<uint32_t>(kVocabRows));
            row[idx] = 8.0f + 3.0f * static_cast<float>(p % 4) + 0.1f * static_cast<float>(m);
        }
    }

    std::vector<float> cpu_logits = h_logits;
    std::vector<float> cpu_max(kM, -1e30f);
    std::vector<int32_t> cpu_argmax(kM, 0);
    std::vector<double> cpu_sum(kM, 0.0);
    for (int m = 0; m < kM; ++m) {
        float* row = cpu_logits.data() + static_cast<size_t>(m) * static_cast<size_t>(kVocabRows);
        for (int v = 0; v < kVocabRows; ++v) {
            const int gtok = kVocabOff + v;
            bool seen = ((h_bits[static_cast<size_t>(gtok >> 5)] >> (gtok & 31)) & 1u) not_eq 0u;
            if (not seen) {
                for (int a = 0; a < h_anc_len[static_cast<size_t>(m)]; ++a) {
                    if (h_anc[static_cast<size_t>(m * 16 + a)] == gtok) { seen = true; break; }
                }
            }
            if (seen) row[v] = (row[v] > 0.0f) ? (row[v] / kRepPen) : (row[v] * kRepPen);
            if (row[v] > cpu_max[static_cast<size_t>(m)] or
                (row[v] == cpu_max[static_cast<size_t>(m)] and gtok < cpu_argmax[static_cast<size_t>(m)])) {
                cpu_max[static_cast<size_t>(m)] = row[v];
                cpu_argmax[static_cast<size_t>(m)] = gtok;
            }
        }
        double s = 0.0;
        for (int v = 0; v < kVocabRows; ++v) {
            const float dx = (row[v] - cpu_max[static_cast<size_t>(m)]) * kInvTemp;
            if (dx > -22.0f) s += static_cast<double>(std::exp(std::min(dx, 0.0f)));
        }
        cpu_sum[static_cast<size_t>(m)] = s;
    }

    float* d_logits = nullptr; uint32_t* d_bits = nullptr; int32_t* d_anc = nullptr;
    uint8_t* d_anc_len = nullptr; float* d_row_max = nullptr; int32_t* d_row_argmax = nullptr;
    double* d_sum_exp = nullptr; int32_t* d_cids = nullptr; float* d_cexps = nullptr;
    uint32_t* d_ccnt = nullptr; uint32_t* d_covf = nullptr;

    if (not check_hip(hipMalloc(&d_logits, h_logits.size() * sizeof(float)), "d_logits")) return 1;
    if (not check_hip(hipMalloc(&d_bits, h_bits.size() * sizeof(uint32_t)), "d_bits")) return 1;
    if (not check_hip(hipMalloc(&d_anc, h_anc.size() * sizeof(int32_t)), "d_anc")) return 1;
    if (not check_hip(hipMalloc(&d_anc_len, h_anc_len.size()), "d_anc_len")) return 1;
    if (not check_hip(hipMalloc(&d_row_max, kM * sizeof(float)), "d_row_max")) return 1;
    if (not check_hip(hipMalloc(&d_row_argmax, kM * sizeof(int32_t)), "d_row_argmax")) return 1;
    if (not check_hip(hipMalloc(&d_sum_exp, kM * sizeof(double)), "d_sum_exp")) return 1;
    if (not check_hip(hipMalloc(&d_cids, static_cast<size_t>(kM * kMaxCands) * sizeof(int32_t)), "d_cids")) return 1;
    if (not check_hip(hipMalloc(&d_cexps, static_cast<size_t>(kM * kMaxCands) * sizeof(float)), "d_cexps")) return 1;
    if (not check_hip(hipMalloc(&d_ccnt, kM * sizeof(uint32_t)), "d_ccnt")) return 1;
    if (not check_hip(hipMalloc(&d_covf, kM * sizeof(uint32_t)), "d_covf")) return 1;

    if (not check_hip(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice), "H2D logits")) return 1;
    if (not check_hip(hipMemcpy(d_bits, h_bits.data(), h_bits.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "H2D bits")) return 1;
    if (not check_hip(hipMemcpy(d_anc, h_anc.data(), h_anc.size() * sizeof(int32_t), hipMemcpyHostToDevice), "H2D anc")) return 1;
    if (not check_hip(hipMemcpy(d_anc_len, h_anc_len.data(), h_anc_len.size(), hipMemcpyHostToDevice), "H2D anc_len")) return 1;

    dsv41::launch_wave15_tree_rep_pen_and_argmax(
        d_logits, d_bits, d_anc, d_anc_len, kM, kVocabOff, kVocabRows, kRepPen,
        d_row_max, d_row_argmax, stream);
    dsv41::launch_wave15_tree_softmax_compact(
        d_logits, d_row_max, kM, kVocabOff, kVocabRows, kInvTemp,
        d_sum_exp, d_cids, d_cexps, d_ccnt, d_covf, kMaxCands, stream);
    if (not check_hip(hipStreamSynchronize(stream), "sync tree")) return 1;

    std::vector<float> gpu_max(kM, 0.0f);
    std::vector<int32_t> gpu_argmax(kM, 0);
    std::vector<double> gpu_sum(kM, 0.0);
    std::vector<uint32_t> gpu_cnt(kM, 0u);
    std::vector<uint32_t> gpu_ovf(kM, 0u);
    if (not check_hip(hipMemcpy(gpu_max.data(), d_row_max, kM * sizeof(float), hipMemcpyDeviceToHost), "D2H max")) return 1;
    if (not check_hip(hipMemcpy(gpu_argmax.data(), d_row_argmax, kM * sizeof(int32_t), hipMemcpyDeviceToHost), "D2H argmax")) return 1;
    if (not check_hip(hipMemcpy(gpu_sum.data(), d_sum_exp, kM * sizeof(double), hipMemcpyDeviceToHost), "D2H sum")) return 1;
    if (not check_hip(hipMemcpy(gpu_cnt.data(), d_ccnt, kM * sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H cnt")) return 1;
    if (not check_hip(hipMemcpy(gpu_ovf.data(), d_covf, kM * sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H ovf")) return 1;

    int argmax_diffs = 0;
    double max_rel_sum_err = 0.0;
    uint32_t tot_ovf = 0u;
    uint32_t sum_cands = 0u;
    for (int m = 0; m < kM; ++m) {
        if (gpu_argmax[static_cast<size_t>(m)] not_eq cpu_argmax[static_cast<size_t>(m)]) ++argmax_diffs;
        const double rel = std::fabs(gpu_sum[static_cast<size_t>(m)] - cpu_sum[static_cast<size_t>(m)]) /
                           std::max(1e-12, cpu_sum[static_cast<size_t>(m)]);
        max_rel_sum_err = std::max(max_rel_sum_err, rel);
        tot_ovf += gpu_ovf[static_cast<size_t>(m)];
        sum_cands += gpu_cnt[static_cast<size_t>(m)];
    }
    std::printf("[GPU-PARITY-2] tree_rep_pen_argmax+softmax_compact: M=%d argmax_diffs=%d max_rel_sum_err=%.3e avg_cands=%.1f ovf=%u\n",
                kM, argmax_diffs, max_rel_sum_err, double(sum_cands) / double(kM), tot_ovf);

    (void)hipFree(d_in); (void)hipFree(d_meta); (void)hipFree(d_out);
    (void)hipFree(d_logits); (void)hipFree(d_bits); (void)hipFree(d_anc); (void)hipFree(d_anc_len);
    (void)hipFree(d_row_max); (void)hipFree(d_row_argmax); (void)hipFree(d_sum_exp);
    (void)hipFree(d_cids); (void)hipFree(d_cexps); (void)hipFree(d_ccnt); (void)hipFree(d_covf);
    (void)hipStreamDestroy(stream);

    const bool ok = (cos1 >= 0.999999) and (bit_diffs == 0) and (neg0_cnt == 0) and (nonfin_cnt == 0) and
                    (argmax_diffs == 0) and (max_rel_sum_err < 1e-6) and (tot_ovf == 0u);
    std::printf("[GPU-PARITY] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
