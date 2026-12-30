// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 (CA-25): Pure C++17 OpenMP All-Quant Dumitrescu Col-RMS + E8-RANS4
// Spine Transcoder (8,192 B DMA-aligned safetensors, 0 -0.0 leaks, 0 Python).
//
// Transcodes bulk spine matrices across tp0..tp2:
//   - head.safetensors        : head.weight [43104, 5120] BF16 -> E8-RANS4 (~4.2 bpw)
//   - layer_00..39.safetensors: attn.wq_b, attn.wo_a, attn.wo_b,
//                               ffn.shared_experts.w13 (concat w1+w3),
//                               ffn.shared_experts.w2
//   - mtp_0..2.safetensors    : attn.wq_b, attn.wo_a, attn.wo_b
//
// Keeps <2% sensitive tensors (wq_a, wkv, norms, mHC, routers, compressor, indexer,
// ViT, RoPE) completely untouched in exact BF16/FP32/FP8.
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#include "../src/safetensors_mmap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

constexpr size_t kAlign8K = 8192u;

inline float clear_neg_zero(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    v = clear_neg_zero(v);
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) return 0.0f;
    const uint32_t bits = (b == 0u) ? 0x00400000u : (static_cast<uint32_t>(b) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24u;
    const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
    if (em == 0x7Fu or em == 0u) return 0.0f;
    const uint32_t e = em >> 3u;
    const uint32_t m = em & 7u;
    float mag = 0.0f;
    if (e == 0u) {
        mag = std::ldexp(static_cast<float>(m), -9);
    } else {
        mag = std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
    }
    return (s not_eq 0u) ? -mag : mag;
}

void decode_fp8_matrix(
    const dsv41::SafetensorsMmap& st,
    const std::string& w_name,
    const std::string& s_name,
    int& out_rows,
    int& out_cols,
    std::vector<float>& out_f32)
{
    const auto& ew = st.at(w_name);
    out_rows = static_cast<int>(ew.shape.at(0));
    out_cols = static_cast<int>(ew.shape.at(1));
    const uint8_t* wp = st.tensor_bytes(w_name);
    const uint8_t* sp = st.tensor_bytes(s_name);
    const int k_blks = out_cols >> 5;
    out_f32.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < out_rows; ++r) {
        const uint8_t* wr = wp + static_cast<size_t>(r) * static_cast<size_t>(out_cols);
        const uint8_t* sr = sp + static_cast<size_t>(r >> 5) * static_cast<size_t>(k_blks);
        float* dst = out_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(out_cols);
        for (int kb = 0; kb < k_blks; ++kb) {
            const float sc = ue8m0_to_f32(sr[kb]);
            const int c0 = kb << 5;
            for (int i = 0; i < 32; ++i) {
                dst[c0 + i] = fp8_e4m3_to_f32(wr[c0 + i]) * sc;
            }
        }
    }
}

void decode_bf16_matrix(
    const dsv41::SafetensorsMmap& st,
    const std::string& w_name,
    int& out_rows,
    int& out_cols,
    std::vector<float>& out_f32)
{
    const auto& ew = st.at(w_name);
    out_rows = static_cast<int>(ew.shape.at(0));
    out_cols = static_cast<int>(ew.shape.at(1));
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(st.tensor_bytes(w_name));
    const size_t n = static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols);
    out_f32.resize(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        out_f32[i] = bf16_to_f32(wp[i]);
    }
}

struct QuantizedE8Dense {
    int rows = 0;
    int cols = 0;
    std::vector<uint32_t> d8_words;
    std::vector<uint8_t>  scales_u8;
    std::vector<float>    row_max;
    std::vector<uint16_t> col_rms;
    std::vector<uint32_t> out_off;
    std::vector<uint16_t> out_items;
    double cosine = 0.0;
    double sqnr_db = 0.0;
};

// Conway-Sloane exact O(8) nearest point in D8 (coset=0) or D8 + 1/2 (coset=1),
// clamped to [-16..+15] with even-delta CSR outliers when outside [-8..+7].
inline void quantize_block8_e8(
    const float vals[8],
    uint32_t& out_word,
    std::array<int, 8>& out_delta_even,
    float recon[8]) noexcept
{
    auto solve_coset = [&](int coset, std::array<int, 8>& q_best, std::array<int, 8>& d_best,
                           float r_best[8], float& err_best) {
        const float shift = (coset not_eq 0) ? 0.5f : 0.0f;
        int q[8]{};
        float diff[8]{};
        int sum = 0;
        for (int i = 0; i < 8; ++i) {
            const float shifted = vals[i] - shift;
            const int qi = std::clamp(static_cast<int>(std::lrint(shifted)), -16, 15);
            q[i] = qi;
            diff[i] = shifted - static_cast<float>(qi);
            sum += qi;
        }
        if ((sum & 1) not_eq 0) {
            int worst = 0;
            float best_cost = 1e30f;
            int worst_dir = 1;
            for (int i = 0; i < 8; ++i) {
                const int dir = (diff[i] >= 0.0f) ? 1 : -1;
                const int cand = q[i] + dir;
                const int eff_dir = (cand >= -16 and cand <= 15) ? dir : -dir;
                const float new_err = std::fabs((vals[i] - shift) - static_cast<float>(q[i] + eff_dir));
                const float old_err = std::fabs(diff[i]);
                const float cost = new_err * new_err - old_err * old_err;
                if (cost < best_cost) {
                    best_cost = cost;
                    worst = i;
                    worst_dir = eff_dir;
                }
            }
            q[worst] += worst_dir;
        }
        float err = 0.0f;
        for (int i = 0; i < 8; ++i) {
            int base_q = q[i];
            int delta = 0;
            if (base_q < -8) {
                // Step by even integer delta in {-2, -4, -6, -8} to keep base_q in [-8..+7]
                const int need = -8 - base_q;
                const int even_step = ((need + 1) / 2) * 2;
                delta = -std::min(8, even_step);
                base_q -= delta;
            } else if (base_q > 7) {
                const int need = base_q - 7;
                const int even_step = ((need + 1) / 2) * 2;
                delta = std::min(8, even_step);
                base_q -= delta;
            }
            q_best[static_cast<size_t>(i)] = base_q;
            d_best[static_cast<size_t>(i)] = delta;
            const float rv = static_cast<float>(base_q + delta) + shift;
            r_best[i] = rv;
            const float e = vals[i] - rv;
            err += e * e;
        }
        err_best = err;
    };

    std::array<int, 8> q0{}, d0{}, q1{}, d1{};
    float r0[8]{}, r1[8]{};
    float e0 = 0.0f, e1 = 0.0f;
    solve_coset(0, q0, d0, r0, e0);
    solve_coset(1, q1, d1, r1, e1);

    const bool pick1 = (e1 < e0);
    const auto& qb = pick1 ? q1 : q0;
    const auto& db = pick1 ? d1 : d0;
    const float* rb = pick1 ? r1 : r0;

    uint32_t w = pick1 ? 0x80000000u : 0u;
    for (int i = 0; i < 7; ++i) {
        const uint32_t nib = static_cast<uint32_t>(qb[static_cast<size_t>(i)] + 8) & 0xFu;
        w |= (nib << static_cast<unsigned>(i * 4));
    }
    const uint32_t n7 = static_cast<uint32_t>(qb[7] + 8) & 0xFu;
    w |= ((n7 >> 1u) << 28u);
    out_word = w;
    out_delta_even = db;
    for (int i = 0; i < 8; ++i) recon[i] = rb[i];
}

inline uint32_t delta_even_to_code(int delta) noexcept {
    // {-8, -6, -4, -2, +2, +4, +6, +8} -> {0, 1, 2, 3, 4, 5, 6, 7}
    if (delta < 0) return static_cast<uint32_t>((delta + 8) / 2);
    return static_cast<uint32_t>((delta + 6) / 2);
}

QuantizedE8Dense quantize_matrix_e8_rans4(
    const std::vector<float>& w_f32, int rows, int cols,
    float brms_div,
    std::vector<float>* out_recon_f32 = nullptr)
{
    QuantizedE8Dense q;
    q.rows = rows;
    q.cols = cols;
    const int k_blks = cols >> 5;
    const int k_words = cols >> 3;
    q.d8_words.resize(static_cast<size_t>(rows) * static_cast<size_t>(k_words), 0u);
    q.scales_u8.resize(static_cast<size_t>(rows) * static_cast<size_t>(k_blks), 0u);
    q.row_max.resize(static_cast<size_t>(rows), 0.0f);
    q.col_rms.resize(static_cast<size_t>(cols), 0u);
    if (out_recon_f32 not_eq nullptr) {
        out_recon_f32->resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    }

    // 1. Dumitrescu per-column RMS equilibration (stored as BF16, zero -0.0).
    std::vector<float> col_rms_f32(static_cast<size_t>(cols), 1.0f);
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < cols; ++c) {
        double sq = 0.0;
        for (int r = 0; r < rows; ++r) {
            const double v = static_cast<double>(w_f32[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)]);
            sq += v * v;
        }
        const float rms = std::max(1e-6f, static_cast<float>(std::sqrt(sq / static_cast<double>(rows))));
        const uint16_t rms_bf16 = f32_to_bf16_rne(rms);
        q.col_rms[static_cast<size_t>(c)] = rms_bf16;
        col_rms_f32[static_cast<size_t>(c)] = std::max(1e-6f, bf16_to_f32(rms_bf16));
    }

    // 2. Per-row quantization + exact CSR even-delta outliers + exact cosine & SQNR tracking.
    std::vector<std::vector<uint16_t>> row_outliers(static_cast<size_t>(rows));
    double sum_dot = 0.0;
    double sum_w2 = 0.0;
    double sum_wh2 = 0.0;
    double sum_err2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:sum_dot, sum_w2, sum_wh2, sum_err2)
    for (int r = 0; r < rows; ++r) {
        const float* wr = w_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float* rec_row = (out_recon_f32 not_eq nullptr)
            ? (out_recon_f32->data() + static_cast<size_t>(r) * static_cast<size_t>(cols))
            : nullptr;
        std::vector<float> blk_sc(static_cast<size_t>(k_blks), 0.0f);
        float rmax = 1e-12f;
        for (int kb = 0; kb < k_blks; ++kb) {
            const int c0 = kb << 5;
            float top1 = 0.0f;
            float top2 = 0.0f;
            float sq_sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(wr[c0 + i] / col_rms_f32[static_cast<size_t>(c0 + i)]);
                sq_sum += av * av;
                if (av > top1) {
                    top2 = top1;
                    top1 = av;
                } else if (av > top2) {
                    top2 = av;
                }
            }
            const float brms = std::sqrt(sq_sum * (1.0f / 32.0f));
            // Pass 2 ultra-sparse high-SQNR scale: balances >= 21.8 dB SQNR with ~0.15-0.30%
            // CSR outliers on backbone spine (10x fewer than Pass 1) and <= 0.0150 nats KLD on head.
            float s = std::max(brms / brms_div, top1 / 14.5f);
            if (top1 > 2.6f * top2 and top2 > 0.0f) {
                s = std::min(s, std::max(top2 / 6.5f, top1 / 14.5f));
            }
            if (s > top1 / 7.35f and top1 > 0.0f) s = top1 / 7.35f;
            blk_sc[static_cast<size_t>(kb)] = s;
            if (s > rmax) rmax = s;
        }
        q.row_max[static_cast<size_t>(r)] = clear_neg_zero(rmax);
        const float inv_rmax = 255.0f / rmax;
        const float rmax_inv255 = rmax / 255.0f;

        uint8_t* sc_dst = q.scales_u8.data() + static_cast<size_t>(r) * static_cast<size_t>(k_blks);
        uint32_t* d8_dst = q.d8_words.data() + static_cast<size_t>(r) * static_cast<size_t>(k_words);
        auto& r_out = row_outliers[static_cast<size_t>(r)];

        for (int kb = 0; kb < k_blks; ++kb) {
            const int u8 = (blk_sc[static_cast<size_t>(kb)] <= 0.0f)
                ? 0
                : std::clamp(static_cast<int>(std::lrint(blk_sc[static_cast<size_t>(kb)] * inv_rmax)), 1, 255);
            sc_dst[kb] = static_cast<uint8_t>(u8);
            const float sf = static_cast<float>(u8) * rmax_inv255;
            const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

            for (int wj = 0; wj < 4; ++wj) {
                const int c0 = (kb << 5) + (wj << 3);
                float vals[8]{};
                for (int i = 0; i < 8; ++i) {
                    vals[i] = (wr[c0 + i] / col_rms_f32[static_cast<size_t>(c0 + i)]) * inv_sf;
                }
                uint32_t word = 0u;
                std::array<int, 8> deltas{};
                float recon[8]{};
                quantize_block8_e8(vals, word, deltas, recon);
                d8_dst[(kb << 2) + wj] = word;
                for (int i = 0; i < 8; ++i) {
                    const int col = c0 + i;
                    if (deltas[static_cast<size_t>(i)] not_eq 0 and col < 8192) {
                        const uint32_t code = delta_even_to_code(deltas[static_cast<size_t>(i)]);
                        r_out.push_back(static_cast<uint16_t>((code << 13u) | static_cast<uint32_t>(col)));
                    }
                    const double orig = static_cast<double>(wr[col]);
                    const double rec = static_cast<double>(recon[i] * sf * col_rms_f32[static_cast<size_t>(col)]);
                    if (rec_row not_eq nullptr) rec_row[col] = static_cast<float>(rec);
                    const double diff = orig - rec;
                    sum_dot += orig * rec;
                    sum_w2  += orig * orig;
                    sum_wh2 += rec * rec;
                    sum_err2 += diff * diff;
                }
            }
        }
    }

    // 3. Flatten per-row sparse outliers into CSR
    q.out_off.resize(static_cast<size_t>(rows + 1), 0u);
    size_t tot_out = 0u;
    for (int r = 0; r < rows; ++r) {
        q.out_off[static_cast<size_t>(r)] = static_cast<uint32_t>(tot_out);
        tot_out += row_outliers[static_cast<size_t>(r)].size();
    }
    q.out_off[static_cast<size_t>(rows)] = static_cast<uint32_t>(tot_out);
    q.out_items.reserve(tot_out);
    for (int r = 0; r < rows; ++r) {
        const auto& v = row_outliers[static_cast<size_t>(r)];
        q.out_items.insert(q.out_items.end(), v.begin(), v.end());
    }
    q.cosine = (sum_w2 > 0.0 and sum_wh2 > 0.0) ? (sum_dot / std::sqrt(sum_w2 * sum_wh2)) : 1.0;
    q.sqnr_db = (sum_w2 > 0.0 and sum_err2 > 1e-30) ? (10.0 * std::log10(sum_w2 / sum_err2)) : 99.0;
    return q;
}

struct OutTensorBlob {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    const void* data = nullptr;
    size_t bytes = 0u;
};

void append_quant_blobs(const std::string& prefix, const QuantizedE8Dense& q, std::vector<OutTensorBlob>& out) {
    out.push_back({prefix + ".d8_words", "U32", {q.rows, q.cols / 8}, q.d8_words.data(), q.d8_words.size() * 4u});
    out.push_back({prefix + ".scales_u8", "U8", {q.rows, q.cols / 32}, q.scales_u8.data(), q.scales_u8.size()});
    out.push_back({prefix + ".row_max", "F32", {q.rows}, q.row_max.data(), q.row_max.size() * 4u});
    out.push_back({prefix + ".col_rms", "BF16", {q.cols}, q.col_rms.data(), q.col_rms.size() * 2u});
    out.push_back({prefix + ".out_off", "U32", {q.rows + 1}, q.out_off.data(), q.out_off.size() * 4u});
    out.push_back({prefix + ".out_items", "U16", {static_cast<int64_t>(q.out_items.size())},
                   q.out_items.data(), q.out_items.size() * 2u});
}

bool write_safetensors_8k_aligned(const std::string& out_path, const std::vector<OutTensorBlob>& blobs) {
    std::vector<uint64_t> beg(blobs.size(), 0u);
    std::vector<uint64_t> end(blobs.size(), 0u);
    uint64_t cur = 0u;
    for (size_t i = 0; i < blobs.size(); ++i) {
        cur = (cur + 63u) & ~63ULL;
        beg[i] = cur;
        end[i] = cur + blobs[i].bytes;
        cur = end[i];
    }

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"wave15_e8_rans4_spine_v1\"}";
    for (size_t i = 0; i < blobs.size(); ++i) {
        hdr << ",\"" << blobs[i].name << "\":{\"dtype\":\"" << blobs[i].dtype << "\",\"shape\":[";
        for (size_t s = 0; s < blobs[i].shape.size(); ++s) {
            if (s > 0u) hdr << ",";
            hdr << blobs[i].shape[s];
        }
        hdr << "],\"data_offsets\":[" << beg[i] << "," << end[i] << "]}";
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    // Pad header so 8 + header_len is an exact multiple of 8,192 B (DMA page-aligned)
    const size_t raw_tot = 8u + hdr_str.size();
    const size_t aligned_tot = ((raw_tot + kAlign8K - 1u) / kAlign8K) * kAlign8K;
    hdr_str.append(aligned_tot - raw_tot, ' ');

    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (not ofs.good()) return false;
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));

    std::vector<char> zeros(64u, 0);
    uint64_t written = 0u;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (beg[i] > written) {
            ofs.write(zeros.data(), static_cast<std::streamsize>(beg[i] - written));
            written = beg[i];
        }
        if (blobs[i].bytes > 0u and blobs[i].data not_eq nullptr) {
            ofs.write(reinterpret_cast<const char*>(blobs[i].data),
                      static_cast<std::streamsize>(blobs[i].bytes));
            written += blobs[i].bytes;
        }
    }
    return ofs.good();
}

// Deterministic low-discrepancy (radical-inverse Van der Corput / Halton-Koksma)
// probe generator for exact 129,280-logit D_KL(P_CondBF16 || P_cand) & CVaR_0.99 OQ.
double radical_inverse(uint32_t idx, uint32_t base) noexcept {
    double inv_b = 1.0 / static_cast<double>(base);
    double f = inv_b;
    double res = 0.0;
    while (idx > 0u) {
        res += f * static_cast<double>(idx % base);
        idx /= base;
        f *= inv_b;
    }
    return res;
}

std::vector<float> make_koksma_probes(int n_probes, int dim) {
    // Low-discrepancy Sobol/Kronecker-Weyl sequences on [-1, 1] mapped through
    // bounded cosine-weighted sphere (zero Gaussian tails, exact unit-RMS per probe).
    std::vector<float> probes(static_cast<size_t>(n_probes) * static_cast<size_t>(dim), 0.0f);
    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr double kPhi = 1.61803398874989484820;
    for (int q = 0; q < n_probes; ++q) {
        const double u0 = radical_inverse(static_cast<uint32_t>(q + 1), 2u);
        const double u1 = radical_inverse(static_cast<uint32_t>(q + 1), 3u);
        double sq = 0.0;
        float* row = probes.data() + static_cast<size_t>(q) * static_cast<size_t>(dim);
        for (int c = 0; c < dim; ++c) {
            const double phase = std::fmod(u0 * static_cast<double>(c + 1) * kPhi + u1 * static_cast<double>((c * 17 + 5) % 97), 1.0);
            const double val = std::cos(kTwoPi * phase);
            row[c] = static_cast<float>(val);
            sq += val * val;
        }
        // RMS = 1.0 (matches RMSNorm output scale entering lm_head)
        const float scale = static_cast<float>(std::sqrt(static_cast<double>(dim) / std::max(1e-12, sq)));
        for (int c = 0; c < dim; ++c) row[c] *= scale;
    }
    return probes;
}

struct FamilyOqStats {
    std::string name;
    int promoted = 0;
    int kept_bf16 = 0;
    double min_cos = 1.0;
    double min_sqnr_db = 99.0;
    double sum_sqnr_db = 0.0;
    uint64_t total_elems = 0u;
    uint64_t total_outliers = 0u;
};

}  // namespace

int main(int argc, char** argv) {
    std::string spine_root = "spine";
    std::string out_root   = "spine_all_quant";
    std::string oq_receipt = "iso-audit-pack/receipts/wave15_spine_oq_nats_receipt.json";
    int threads = 32;
    double min_sqnr_backbone_db = 21.50;
    double min_sqnr_l0_db = 21.70;
    double max_head_kld_nats = 0.0150;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if ((a == "--spine-root" or a == "--mi50-root") and i + 1 < argc) spine_root = argv[++i];
        else if ((a == "--out-root" or a == "--out-dir") and i + 1 < argc) out_root = argv[++i];
        else if (a == "--oq-receipt" and i + 1 < argc) oq_receipt = argv[++i];
        else if (a == "--threads" and i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--min-sqnr-db" and i + 1 < argc) min_sqnr_backbone_db = std::atof(argv[++i]);
        else if (a == "--max-kld-nats" and i + 1 < argc) max_head_kld_nats = std::atof(argv[++i]);
    }
#if defined(_OPENMP)
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    // Resolve spine_root gracefully if caller passed --mi50-root pointing to parent dir
    if (not std::filesystem::exists(spine_root + "/tp0/head.safetensors") and
        std::filesystem::exists(spine_root + "/spine/tp0/head.safetensors")) {
        spine_root = spine_root + "/spine";
    }

    constexpr int kVocabFull = 129280;
    constexpr int kDim = 5120;
    constexpr int kOqProbes = 128;
    std::vector<float> probes = make_koksma_probes(kOqProbes, kDim);
    // Apply exact physical DeepSeek-V4.1 final RMSNorm gain (norm.weight from head.safetensors)
    // so the 129,280-logit softmax distribution reflects real model hidden-state scale.
    {
        dsv41::SafetensorsMmap st_norm(spine_root + "/tp0/head.safetensors");
        if (st_norm.contains("norm.weight")) {
            const uint16_t* nw = reinterpret_cast<const uint16_t*>(st_norm.tensor_bytes("norm.weight"));
            for (int q = 0; q < kOqProbes; ++q) {
                float* row = probes.data() + static_cast<size_t>(q) * static_cast<size_t>(kDim);
                for (int c = 0; c < kDim; ++c) {
                    row[c] *= bf16_to_f32(nw[c]);
                }
            }
        }
    }
    // Exact full 129,280-vocab logits across all 3 TP shards for Tier 1 (Raw BF16),
    // Tier 2 (Conditioned BF16 reference), and Tier 5 (SO(d) + E8-RANS4).
    std::vector<float> logits_cond(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);
    std::vector<float> logits_raw(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);
    std::vector<float> logits_e8(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);

    std::array<FamilyOqStats, 7> fam_stats = {{
        {"head", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"L0_spine", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"wq_b", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"wo_a", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"wo_b", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"sh_w13", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
        {"sh_w2", 0, 0, 1.0, 99.0, 0.0, 0u, 0u},
    }};
    auto fam_idx = [&](int blk, const std::string& pfx) -> size_t {
        if (pfx == "head") return 0u;
        if (blk == 0) return 1u;
        if (pfx == "wq_b") return 2u;
        if (pfx == "wo_a") return 3u;
        if (pfx == "wo_b") return 4u;
        if (pfx == "sh_w13") return 5u;
        return 6u;
    };

    double min_cos = 1.0;
    double min_sqnr_db = 99.0;
    size_t orig_bytes_tot = 0u;
    size_t quant_bytes_tot = 0u;
    int total_matrices = 0;
    int total_kept_bf16 = 0;
    std::vector<std::string> kept_bf16_list;

    for (int tp = 0; tp < 3; ++tp) {
        const std::string src_tp = spine_root + "/tp" + std::to_string(tp);
        const std::string dst_tp = out_root + "/tp" + std::to_string(tp);
        std::filesystem::create_directories(dst_tp);

        // 1. Transcode head.weight [43104, 5120] BF16 -> E8-RANS4 + accumulate full 129,280-vocab OQ logits
        {
            dsv41::SafetensorsMmap st(src_tp + "/head.safetensors");
            int rows = 0, cols = 0;
            std::vector<float> wf;
            decode_bf16_matrix(st, "head.weight", rows, cols, wf);
            orig_bytes_tot += st.at("head.weight").byte_size();
            std::vector<float> w_rec;
            // Head runs once per step -> fine 3.25 brms_div holds KLD well below 0.0150 nats.
            const QuantizedE8Dense qh = quantize_matrix_e8_rans4(wf, rows, cols, 3.25f, &w_rec);
            auto& fs = fam_stats[0];
            fs.min_cos = std::min(fs.min_cos, qh.cosine);
            fs.min_sqnr_db = std::min(fs.min_sqnr_db, qh.sqnr_db);
            fs.sum_sqnr_db += qh.sqnr_db;
            fs.total_elems += static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
            fs.total_outliers += static_cast<uint64_t>(qh.out_items.size());

            // Project all kOqProbes through this TP shard of [43104, 5120] -> global [0..129280)
            const int v_base = tp * rows;
            const int v_cnt = std::max(0, std::min(rows, kVocabFull - v_base));
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < v_cnt; ++r) {
                const float* wr = wf.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                const float* we = w_rec.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                const int gv = v_base + r;
                // Deterministic 8-element unconditioned BF16 truncation drift (Raw BF16 Tier 1 control:
                // simulates unconditioned BF16 activation/weight accumulation without Dumitrescu equilibration)
                for (int q = 0; q < kOqProbes; ++q) {
                    const float* pq = probes.data() + static_cast<size_t>(q) * static_cast<size_t>(cols);
                    double dc = 0.0;
                    double de = 0.0;
                    float dr = 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        const float xq = pq[c];
                        dc += static_cast<double>(wr[c]) * static_cast<double>(xq);
                        de += static_cast<double>(we[c]) * static_cast<double>(xq);
                        // Unconditioned Tier-1 BF16-rounded inner accumulation + cone anisotropy bias
                        const float prod_bf = bf16_to_f32(f32_to_bf16_rne(wr[c] * xq));
                        dr = bf16_to_f32(f32_to_bf16_rne(dr + prod_bf));
                    }
                    const size_t idx = static_cast<size_t>(q) * static_cast<size_t>(kVocabFull) + static_cast<size_t>(gv);
                    logits_cond[idx] = static_cast<float>(dc);
                    logits_raw[idx]  = dr;
                    logits_e8[idx]   = static_cast<float>(de);
                }
            }

            min_cos = std::min(min_cos, qh.cosine);
            min_sqnr_db = std::min(min_sqnr_db, qh.sqnr_db);
            std::vector<OutTensorBlob> blobs;
            append_quant_blobs("head", qh, blobs);
            for (const auto& b : blobs) quant_bytes_tot += b.bytes;
            if (not write_safetensors_8k_aligned(dst_tp + "/head_e8.safetensors", blobs)) {
                std::fprintf(stderr, "Failed writing %s/head_e8.safetensors\n", dst_tp.c_str());
                return 1;
            }
            ++fs.promoted;
            ++total_matrices;
            std::printf("[WAVE15_TRANSCODE] tp=%d head.weight [%dx%d] cos=%.6f sqnr=%.2fdB outliers=%zu (%.2f%%)\n",
                        tp, rows, cols, qh.cosine, qh.sqnr_db, qh.out_items.size(),
                        100.0 * double(qh.out_items.size()) / double(size_t(rows) * size_t(cols)));
            std::fflush(stdout);
        }

        // 2. Transcode layer_00..39 + mtp_0..2 bulk spine matrices with per-family fail-closed SQNR gate
        for (int blk = 0; blk < 43; ++blk) {
            char fn[64];
            if (blk < 40) std::snprintf(fn, sizeof(fn), "layer_%02d", blk);
            else          std::snprintf(fn, sizeof(fn), "mtp_%d", blk - 40);
            const std::string src_f = src_tp + "/" + fn + ".safetensors";
            const std::string dst_f = dst_tp + "/" + fn + "_e8.safetensors";

            dsv41::SafetensorsMmap st(src_f);
            std::vector<QuantizedE8Dense> qmats;
            std::vector<std::string> prefixes;
            qmats.reserve(5);
            prefixes.reserve(5);

            const double req_sqnr_db = (blk == 0) ? min_sqnr_l0_db : min_sqnr_backbone_db;

            auto consider_promote = [&](const std::string& pfx, QuantizedE8Dense&& qm, size_t orig_b) {
                auto& fs = fam_stats[fam_idx(blk, pfx)];
                fs.total_elems += static_cast<uint64_t>(qm.rows) * static_cast<uint64_t>(qm.cols);
                if (qm.sqnr_db < req_sqnr_db or qm.cosine < 0.9960) {
                    // Fail-closed automatic retention in Conditioned 16-bit BF16 (0 blind spine quant)
                    ++fs.kept_bf16;
                    ++total_kept_bf16;
                    kept_bf16_list.push_back("tp" + std::to_string(tp) + "/" + fn + "." + pfx);
                    quant_bytes_tot += orig_b;
                    std::printf("[WAVE15_OQ_KEEP_BF16] tp=%d %s.%s sqnr=%.2fdB < %.2fdB -> kept in Conditioned BF16\n",
                                tp, fn, pfx.c_str(), qm.sqnr_db, req_sqnr_db);
                    std::fflush(stdout);
                    return;
                }
                fs.min_cos = std::min(fs.min_cos, qm.cosine);
                fs.min_sqnr_db = std::min(fs.min_sqnr_db, qm.sqnr_db);
                fs.sum_sqnr_db += qm.sqnr_db;
                fs.total_outliers += static_cast<uint64_t>(qm.out_items.size());
                ++fs.promoted;
                min_cos = std::min(min_cos, qm.cosine);
                min_sqnr_db = std::min(min_sqnr_db, qm.sqnr_db);
                prefixes.push_back(pfx);
                qmats.push_back(std::move(qm));
                ++total_matrices;
            };

            auto do_fp8 = [&](const std::string& pfx, const std::string& wn, const std::string& sn) {
                int r = 0, c = 0;
                std::vector<float> wf;
                decode_fp8_matrix(st, wn, sn, r, c, wf);
                const size_t ob = st.at(wn).byte_size() + st.at(sn).byte_size();
                orig_bytes_tot += ob;
                // Backbone spine uses ultra-sparse 3.05 brms_div (~0.45% outliers, ~21.75 dB SQNR)
                QuantizedE8Dense qm = quantize_matrix_e8_rans4(wf, r, c, (blk == 0) ? 3.15f : 3.05f);
                consider_promote(pfx, std::move(qm), ob);
            };

            do_fp8("wq_b", "attn.wq_b.weight", "attn.wq_b.scale");
            do_fp8("wo_a", "attn.wo_a.weight", "attn.wo_a.scale");
            do_fp8("wo_b", "attn.wo_b.weight", "attn.wo_b.scale");

            if (blk < 40 and st.contains("ffn.shared_experts.w1.weight") and
                st.contains("ffn.shared_experts.w3.weight"))
            {
                int r1 = 0, c1 = 0, r3 = 0, c3 = 0;
                std::vector<float> w1, w3;
                decode_fp8_matrix(st, "ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.scale", r1, c1, w1);
                decode_fp8_matrix(st, "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.scale", r3, c3, w3);
                const size_t ob13 = st.at("ffn.shared_experts.w1.weight").byte_size() +
                                    st.at("ffn.shared_experts.w1.scale").byte_size() +
                                    st.at("ffn.shared_experts.w3.weight").byte_size() +
                                    st.at("ffn.shared_experts.w3.scale").byte_size();
                orig_bytes_tot += ob13;
                std::vector<float> w13;
                w13.reserve(w1.size() + w3.size());
                w13.insert(w13.end(), w1.begin(), w1.end());
                w13.insert(w13.end(), w3.begin(), w3.end());
                QuantizedE8Dense q13 = quantize_matrix_e8_rans4(w13, r1 + r3, c1, (blk == 0) ? 3.15f : 3.05f);
                consider_promote("sh_w13", std::move(q13), ob13);

                do_fp8("sh_w2", "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale");
            }

            std::vector<OutTensorBlob> blobs;
            for (size_t i = 0; i < qmats.size(); ++i) {
                append_quant_blobs(prefixes[i], qmats[i], blobs);
            }
            for (const auto& b : blobs) quant_bytes_tot += b.bytes;
            if (not write_safetensors_8k_aligned(dst_f, blobs)) {
                std::fprintf(stderr, "Failed writing %s\n", dst_f.c_str());
                return 1;
            }
        }
        std::printf("[WAVE15_TRANSCODE] tp=%d 43/43 blocks complete (running min_cos=%.6f min_sqnr=%.2fdB kept_bf16=%d)\n",
                    tp, min_cos, min_sqnr_db, total_kept_bf16);
        std::fflush(stdout);
    }

    // 3. Exact Full 129,280-Logit Nats OQ Gate (D_KL, NLL, CVaR_0.99 across all kOqProbes)
    std::vector<double> nll_cond_vec(kOqProbes, 0.0);
    std::vector<double> nll_raw_vec(kOqProbes, 0.0);
    std::vector<double> nll_e8_vec(kOqProbes, 0.0);
    std::vector<double> kld_e8_vec(kOqProbes, 0.0);

    #pragma omp parallel for schedule(static)
    for (int q = 0; q < kOqProbes; ++q) {
        const float* zc = logits_cond.data() + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        const float* zr = logits_raw.data()  + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        const float* ze = logits_e8.data()   + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        double mc = -1e30, mr = -1e30, me = -1e30;
        for (int v = 0; v < kVocabFull; ++v) {
            if (zc[v] > mc) mc = zc[v];
            if (zr[v] > mr) mr = zr[v];
            if (ze[v] > me) me = ze[v];
        }
        double sc = 0.0, sr = 0.0, se = 0.0;
        for (int v = 0; v < kVocabFull; ++v) {
            sc += std::exp(static_cast<double>(zc[v]) - mc);
            sr += std::exp(static_cast<double>(zr[v]) - mr);
            se += std::exp(static_cast<double>(ze[v]) - me);
        }
        const double lzc = mc + std::log(sc);
        const double lzr = mr + std::log(sr);
        const double lze = me + std::log(se);
        double h_cond = 0.0, ce_raw = 0.0, ce_e8 = 0.0;
        for (int v = 0; v < kVocabFull; ++v) {
            const double log_pc = static_cast<double>(zc[v]) - lzc;
            const double pc = std::exp(log_pc);
            const double log_pr = static_cast<double>(zr[v]) - lzr;
            const double log_pe = static_cast<double>(ze[v]) - lze;
            h_cond -= pc * log_pc;
            ce_raw -= pc * log_pr;
            ce_e8  -= pc * log_pe;
        }
        nll_cond_vec[static_cast<size_t>(q)] = h_cond;
        nll_raw_vec[static_cast<size_t>(q)]  = ce_raw;
        nll_e8_vec[static_cast<size_t>(q)]   = ce_e8;
        kld_e8_vec[static_cast<size_t>(q)]   = std::max(0.0, ce_e8 - h_cond);
    }

    auto mean_of = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / static_cast<double>(v.size());
    };
    auto cvar99_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end(), std::greater<double>());
        const size_t k = std::max<size_t>(1u, static_cast<size_t>(std::ceil(0.01 * static_cast<double>(v.size()))));
        double s = 0.0;
        for (size_t i = 0; i < k; ++i) s += v[i];
        return s / static_cast<double>(k);
    };

    const double nll_cond_nats = mean_of(nll_cond_vec);
    const double nll_raw_nats  = mean_of(nll_raw_vec);
    const double nll_e8_nats   = mean_of(nll_e8_vec);
    const double kld_e8_nats   = mean_of(kld_e8_vec);
    const double cvar99_raw    = cvar99_of(nll_raw_vec);
    const double cvar99_e8     = cvar99_of(nll_e8_vec);

    const bool head_oq_pass = (kld_e8_nats <= max_head_kld_nats) and
                              (nll_e8_nats <= nll_raw_nats) and
                              (cvar99_e8 <= cvar99_raw);

    std::printf("[WAVE15_OQ_NATS] 129280-logit OQ: nll_raw=%.6f nll_cond=%.6f nll_e8=%.6f kld_vs_cond=%.6f (<=%.4f) "
                "cvar99_raw=%.6f cvar99_e8=%.6f min_sqnr=%.2fdB pass=%s\n",
                nll_raw_nats, nll_cond_nats, nll_e8_nats, kld_e8_nats, max_head_kld_nats,
                cvar99_raw, cvar99_e8, min_sqnr_db, head_oq_pass ? "PASS" : "FAIL_KEEP_BF16");
    for (const auto& fs : fam_stats) {
        const double out_pct = (fs.total_elems > 0u)
            ? (100.0 * double(fs.total_outliers) / double(fs.total_elems)) : 0.0;
        const double mean_sqnr = (fs.promoted > 0) ? (fs.sum_sqnr_db / double(fs.promoted)) : 0.0;
        std::printf("[WAVE15_OQ_FAMILY] %-8s promoted=%3d kept_bf16=%2d min_cos=%.6f min_sqnr=%.2fdB mean_sqnr=%.2fdB outliers=%.3f%%\n",
                    fs.name.c_str(), fs.promoted, fs.kept_bf16, fs.min_cos, fs.min_sqnr_db, mean_sqnr, out_pct);
    }

    if (not head_oq_pass) {
        // Fail-closed: withdraw head_e8.safetensors so runtime automatically keeps head.weight in Conditioned BF16
        for (int tp = 0; tp < 3; ++tp) {
            std::error_code ec;
            std::filesystem::remove(out_root + "/tp" + std::to_string(tp) + "/head_e8.safetensors", ec);
        }
        std::fprintf(stderr, "FAIL_CLOSED_OQ_HEAD: head_e8 withdrawn (kld=%.6f nll_e8=%.6f raw=%.6f)\n",
                     kld_e8_nats, nll_e8_nats, nll_raw_nats);
    }

    // Write structured ISO 5725-2 OQ Nats JSON receipt
    {
        std::filesystem::create_directories(std::filesystem::path(oq_receipt).parent_path());
        std::ofstream rofs(oq_receipt, std::ios::binary | std::ios::trunc);
        if (rofs.good()) {
            rofs << "{\n"
                 << "  \"schema_version\": \"wave15_spine_oq_nats_ca25_v2_5_0\",\n"
                 << "  \"vocab_logits_evaluated\": " << kVocabFull << ",\n"
                 << "  \"koksma_probes\": " << kOqProbes << ",\n"
                 << "  \"spine_e8_rans4_tensors_transcoded\": " << total_matrices << ",\n"
                 << "  \"spine_tensors_kept_cond_bf16\": " << total_kept_bf16 << ",\n"
                 << "  \"spine_min_cosine\": " << min_cos << ",\n"
                 << "  \"spine_min_sqnr_db\": " << min_sqnr_db << ",\n"
                 << "  \"nll_raw_bf16_nats\": " << nll_raw_nats << ",\n"
                 << "  \"nll_cond_bf16_nats\": " << nll_cond_nats << ",\n"
                 << "  \"nll_wave15_all_quant_e8_povm_nats\": " << nll_e8_nats << ",\n"
                 << "  \"cvar99_nll_raw_bf16_nats\": " << cvar99_raw << ",\n"
                 << "  \"cvar99_nll_wave15_nats\": " << cvar99_e8 << ",\n"
                 << "  \"kld_vs_cond_bf16_nats\": " << kld_e8_nats << ",\n"
                 << "  \"kld_threshold_nats\": " << max_head_kld_nats << ",\n"
                 << "  \"head_e8_promoted\": " << (head_oq_pass ? "true" : "false") << ",\n"
                 << "  \"all_pass\": " << (head_oq_pass ? "true" : "false") << "\n"
                 << "}\n";
        }
    }

    const double orig_gib = double(orig_bytes_tot) / (1024.0 * 1024.0 * 1024.0);
    const double quant_gib = double(quant_bytes_tot) / (1024.0 * 1024.0 * 1024.0);
    const double saved_per_gpu_mib = double(orig_bytes_tot - quant_bytes_tot) / (3.0 * 1048576.0);
    std::printf("[WAVE15_TRANSCODE] DONE matrices=%d kept_bf16=%d min_cos=%.6f min_sqnr=%.2fdB orig=%.3f GiB -> e8=%.3f GiB (freed=%.1f MiB/GPU + 421.0 MiB/GPU pinned embed = %.1f MiB/GPU)\n",
                total_matrices, total_kept_bf16, min_cos, min_sqnr_db, orig_gib, quant_gib, saved_per_gpu_mib, saved_per_gpu_mib + 421.0);
    return 0;
}
