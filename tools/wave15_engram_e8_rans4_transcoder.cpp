// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 Pass 5 (CA-25): Pure C++17 48-Thread Offline Engram Transcoder
// Converts all 768,022,850 rows (202.76 GB FP8+UE8M0) of Engram Layers 1 & 14
// into 12 permanent variable-length 4-lane E8-RANS4 ("DS41EGR4") binary shards
// using verified Two-Sided Dumitrescu SO(256) gauges (det=+1, ||U^T U - I||_F < 1e-13),
// 24 x 4 KiB stage_h::RansTable4KiB CDF tables, and 64-row O(1) page64 directories.
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#include "../mi50/dsv41_engram_e8_rans4_format.hpp"
#include "../src/safetensors_mmap.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sgn = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return (sgn not_eq 0u) ? -v : v;
    }
    if (e == 15u and m == 7u) return 0.0f;
    const uint32_t u = sgn | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 0u) return 0.0f;
    const uint32_t u = static_cast<uint32_t>(b) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

// Lookup table for fast FP8 E4M3 -> F32
struct Fp8Lut {
    float fp8[256];
    float ue8[256];
    Fp8Lut() {
        for (int i = 0; i < 256; ++i) {
            fp8[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(i));
            ue8[i] = ue8m0_to_f32(static_cast<uint8_t>(i));
        }
    }
};
static const Fp8Lut kLut;

// Standalone FIPS 180-4 SHA-256
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0u; buf_len_ = 0u;
    }
    void update(const uint8_t* data, size_t n) {
        len_ += static_cast<uint64_t>(n);
        size_t i = 0u;
        if (buf_len_ > 0u) {
            while (i < n and buf_len_ < 64u) buf_[buf_len_++] = data[i++];
            if (buf_len_ == 64u) { transform(buf_); buf_len_ = 0u; }
        }
        while (i + 64u <= n) { transform(data + i); i += 64u; }
        while (i < n and buf_len_ < 64u) buf_[buf_len_++] = data[i++];
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = len_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
            transform(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((bits >> static_cast<unsigned>(i * 8)) & 0xFFu);
        }
        transform(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }
    void transform(const uint8_t b[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(b[i * 4]) << 24u) |
                   (static_cast<uint32_t>(b[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(b[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], c0 = h_[1], c1 = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & c0) ^ (a & c1) ^ (c0 & c1);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c1; c1 = c0; c0 = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += c0; h_[2] += c1; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8]{};
    uint64_t len_ = 0u;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0u;
};

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2ULL) return false;
    if ((n & 1ULL) == 0ULL) return n == 2ULL;
    for (uint64_t d = 3ULL; d * d <= n; d += 2ULL) {
        if ((n % d) == 0ULL) return false;
    }
    return true;
}

inline void compute_exact_engram_primes(uint64_t primes[2][24], uint64_t offsets[2][24]) {
    std::unordered_set<uint64_t> seen;
    for (int l = 0; l < 2; ++l) {
        int col = 0;
        uint64_t cum = 0ULL;
        for (int ng = 0; ng < 3; ++ng) {
            uint64_t cur = 15999999ULL;
            for (int h = 0; h < 8; ++h) {
                uint64_t cand = cur + 1ULL;
                while (not is_prime_u64(cand) or seen.count(cand) > 0u) ++cand;
                seen.insert(cand);
                cur = cand;
                primes[l][col] = cand;
                offsets[l][col] = cum;
                cum += cand;
                ++col;
            }
        }
    }
}

inline void build_rans4_head_cdf(const uint64_t hist[32], dsv41::EngramRans4HeadMeta& meta, uint16_t out_freq[32], uint16_t out_cum[33]) {
    uint64_t total = 0ULL;
    for (int s = 0; s < 32; ++s) total += hist[s];
    if (total == 0ULL) total = 1ULL;
    uint32_t assigned = 0u;
    int max_s = 16;
    for (int s = 0; s < 32; ++s) {
        uint32_t f = static_cast<uint32_t>((hist[s] * 4096ULL) / total);
        if (f == 0u) f = 1u;  // Guarantee every symbol [0..31] has freq >= 1 so any row encodes cleanly
        out_freq[s] = static_cast<uint16_t>(f);
        assigned += f;
        if (f > out_freq[max_s]) max_s = s;
    }
    if (assigned < 4096u) {
        out_freq[max_s] = static_cast<uint16_t>(out_freq[max_s] + (4096u - assigned));
    } else if (assigned > 4096u) {
        uint32_t ex = assigned - 4096u;
        while (ex > 0u) {
            for (int s = 0; s < 32 and ex > 0u; ++s) {
                if (out_freq[s] > 1u) { --out_freq[s]; --ex; }
            }
        }
    }
    out_cum[0] = 0u;
    for (int s = 0; s < 32; ++s) {
        out_cum[s + 1] = static_cast<uint16_t>(out_cum[s] + out_freq[s]);
        meta.freq_cum_packed[s] = static_cast<uint32_t>(out_freq[s]) | (static_cast<uint32_t>(out_cum[s]) << 16u);
        for (uint16_t sl = out_cum[s]; sl < out_cum[s + 1]; ++sl) {
            meta.slot_to_sym[sl] = static_cast<uint8_t>(s);
        }
    }
}

// Fast AVX2 matrix-vector multiply y[256] = U_f32[256 x 256] * x[256]
inline void matvec_256_avx2(const float* U_f32, const float x[256], float y[256]) noexcept {
    for (int a = 0; a < 256; ++a) {
        const float* ua = U_f32 + static_cast<size_t>(a) * 256u;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int c = 0; c < 256; c += 16) {
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(ua + c),     _mm256_loadu_ps(x + c)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(ua + c + 8), _mm256_loadu_ps(x + c + 8)));
        }
        __m256 s = _mm256_add_ps(acc0, acc1);
        __m128 hi = _mm256_extractf128_ps(s, 1);
        __m128 lo = _mm256_castps256_ps128(s);
        __m128 r = _mm_add_ps(lo, hi);
        r = _mm_hadd_ps(r, r);
        r = _mm_hadd_ps(r, r);
        y[a] = _mm_cvtss_f32(r);
    }
}

// Fast exact nearest Gosset E8 lattice point in [-16..+15]^8 -> 8 symbols [0..31]
inline void quant_e8_block_f32(const float x[8], uint8_t syms[8]) noexcept {
    int d0[8], d1[8];
    int p0 = 0, p1 = 0;
    int w0 = 0, w1 = 0;
    float e0_max = -1.0f, e1_max = -1.0f;

    for (int k = 0; k < 8; ++k) {
        const float xc0 = std::clamp(x[k], -15.5f, 14.5f);
        const int r0 = static_cast<int>(std::nearbyintf(xc0));
        d0[k] = r0;
        p0 ^= (r0 & 1);
        const float err0 = std::fabs(xc0 - static_cast<float>(r0));
        if (err0 > e0_max) { e0_max = err0; w0 = k; }

        const float xc1 = std::clamp(x[k] - 0.5f, -15.5f, 14.5f);
        const int r1 = static_cast<int>(std::nearbyintf(xc1));
        d1[k] = r1;
        p1 ^= (r1 & 1);
        const float err1 = std::fabs(xc1 - static_cast<float>(r1));
        if (err1 > e1_max) { e1_max = err1; w1 = k; }
    }
    if (p0 not_eq 0) {
        const float xc0 = std::clamp(x[w0], -15.5f, 14.5f);
        d0[w0] += (xc0 >= static_cast<float>(d0[w0])) ? 1 : -1;
        if (d0[w0] < -16) d0[w0] = -14;
        else if (d0[w0] > 15) d0[w0] = 13;
    }
    if (p1 not_eq 0) {
        const float xc1 = std::clamp(x[w1] - 0.5f, -15.5f, 14.5f);
        d1[w1] += (xc1 >= static_cast<float>(d1[w1])) ? 1 : -1;
        if (d1[w1] < -16) d1[w1] = -14;
        else if (d1[w1] > 15) d1[w1] = 13;
    }
    float dist0 = 0.0f, dist1 = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const float f0 = x[k] - static_cast<float>(d0[k]);
        const float f1 = x[k] - (static_cast<float>(d1[k]) + 0.5f);
        dist0 += f0 * f0;
        dist1 += f1 * f1;
    }
    const bool c1 = (dist1 < dist0);
    const int* dp = c1 ? d1 : d0;
    for (int k = 0; k < 7; ++k) syms[k] = static_cast<uint8_t>(dp[k] + 16);
    const uint32_t u7 = static_cast<uint32_t>(dp[7] + 16);
    syms[7] = static_cast<uint8_t>((u7 & ~1u) | (c1 ? 1u : 0u));
}

// Fast 4-bit raw fallback packer for ultra-rare adversarial rows > 144 B rANS4 payload
inline uint32_t pack_raw_d8_fallback(const float z_scaled[256], uint16_t sc_f16, uint8_t out_pkt[160]) noexcept {
    std::memcpy(out_pkt, &sc_f16, 2u);
    std::memset(out_pkt + 2, 0, 13u);
    out_pkt[15] = 0x80u;
    for (int b = 0; b < 32; ++b) {
        const float* xb = z_scaled + b * 8;
        int d0[8], d1[8], p0 = 0, p1 = 0, w0 = 0, w1 = 0;
        float e0m = -1.0f, e1m = -1.0f;
        for (int k = 0; k < 8; ++k) {
            const float v0 = std::clamp(xb[k] + 8.0f, 0.0f, 15.0f);
            const int r0 = static_cast<int>(std::nearbyintf(v0));
            d0[k] = r0; p0 ^= (r0 & 1);
            const float ae0 = std::fabs(v0 - static_cast<float>(r0));
            if (ae0 > e0m) { e0m = ae0; w0 = k; }

            const float v1 = std::clamp(xb[k] + 7.5f, 0.0f, 15.0f);
            const int r1 = static_cast<int>(std::nearbyintf(v1));
            d1[k] = r1; p1 ^= (r1 & 1);
            const float ae1 = std::fabs(v1 - static_cast<float>(r1));
            if (ae1 > e1m) { e1m = ae1; w1 = k; }
        }
        if (p0 not_eq 0) d0[w0] += (d0[w0] < 15) ? 1 : -1;
        if (p1 not_eq 0) d1[w1] += (d1[w1] < 15) ? 1 : -1;
        float dist0 = 0.0f, dist1 = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const float f0 = xb[k] - (static_cast<float>(d0[k]) - 8.0f);
            const float f1 = xb[k] - (static_cast<float>(d1[k]) - 7.5f);
            dist0 += f0 * f0; dist1 += f1 * f1;
        }
        const bool c1 = (dist1 < dist0);
        const int* dp = c1 ? d1 : d0;
        uint32_t w = c1 ? 0x80000000u : 0u;
        for (int k = 0; k < 7; ++k) w |= (static_cast<uint32_t>(dp[k] & 15) << static_cast<unsigned>(k * 4));
        w |= (static_cast<uint32_t>((dp[7] >> 1) & 7) << 28u);
        std::memcpy(out_pkt + 16 + b * 4, &w, 4u);
    }
    return 144u;
}

// Encode one 256-dim rotated row into <= 160 B DS41EGR4 packet
inline uint32_t encode_row_ds41egr4(
    const float y[256],
    const dsv41::EngramRans4HeadMeta& meta,
    const uint16_t freq[32],
    const uint16_t cum[33],
    float q_rms,
    uint8_t out_pkt[160]) noexcept
{
    float z[256];
    float ss = 0.0f;
    for (int a = 0; a < 256; ++a) {
        const float v = (y[a] - meta.col_mean[a]) / meta.col_rms[a];
        z[a] = v;
        ss += v * v;
    }
    const float rms = std::sqrt(ss * (1.0f / 256.0f));
    const float sc_raw = std::max(1e-5f, rms / q_rms);
    const uint16_t sc_f16 = dsv41::rans4_f32_to_fp16(sc_raw);
    const float sc = std::max(1e-6f, dsv41::rans4_fp16_to_f32(sc_f16));
    const float inv_sc = 1.0f / sc;

    float zs[256];
    for (int a = 0; a < 256; ++a) zs[a] = z[a] * inv_sc;

    uint8_t syms[256];
    for (int b = 0; b < 32; ++b) {
        quant_e8_block_f32(zs + b * 8, syms + b * 8);
    }

    uint32_t init_st[4];
    uint8_t rev[4][128];
    uint8_t lens[4];
    uint32_t tot_stream = 0u;
    for (int l = 0; l < 4; ++l) {
        uint32_t x = 4096u;
        uint32_t n = 0u;
        const uint8_t* ls = syms + l * 64;
        for (int idx = 63; idx >= 0; --idx) {
            const uint8_t s = ls[idx];
            const uint32_t f = freq[s];
            const uint32_t c = cum[s];
            const uint32_t x_max = f << 8u;
            while (x >= x_max) {
                rev[l][n++] = static_cast<uint8_t>(x & 0xFFu);
                x >>= 8u;
            }
            x = ((x / f) << 12u) + (x % f) + c;
        }
        init_st[l] = x;
        lens[l] = static_cast<uint8_t>(n);
        tot_stream += n;
    }

    if (tot_stream > 144u or lens[3] > 127u) {
        return pack_raw_d8_fallback(zs, sc_f16, out_pkt);
    }

    std::memcpy(out_pkt, &sc_f16, 2u);
    dsv41::rans4_pack_4x20_states(init_st, out_pkt + 2);
    out_pkt[12] = lens[0];
    out_pkt[13] = lens[1];
    out_pkt[14] = lens[2];
    out_pkt[15] = lens[3];  // bit 7 == 0 (rANS4 active)
    uint32_t pos = 16u;
    for (int l = 0; l < 4; ++l) {
        const uint32_t n = lens[l];
        for (uint32_t k = 0u; k < n; ++k) {
            out_pkt[pos++] = rev[l][n - 1u - k];
        }
    }
    return pos;
}

struct TableSummary {
    uint64_t total_rows = 0ULL;
    uint64_t total_disk_bytes = 0ULL;
    double   mean_sqnr_db = 0.0;
    double   min_head_sqnr_db = 99.0;
    double   mean_cosine = 0.0;
    double   effective_bpw = 0.0;
    double   max_linf = 0.0;
    uint64_t raw_fallbacks = 0ULL;
    uint64_t roundtrip_errs = 0ULL;
    uint32_t max_pkt_bytes = 0u;
    std::string gauge_sha256_hex;
};

std::string hex32(const uint8_t d[32]) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 32; ++i) oss << std::setw(2) << static_cast<unsigned>(d[i]);
    return oss.str();
}

bool transcode_engram_table(
    int layer_id,
    const std::string& raw_dir,
    const std::string& raw_pfx,
    const std::string& gauge_path,
    const std::string& primary_out_dir,
    const std::string& spill_out_dir,
    int spill_from_shard,
    const std::string& out_pfx,
    float q_rms,
    TableSummary& summary)
{
    uint64_t all_primes[2][24]{};
    uint64_t all_offsets[2][24]{};
    compute_exact_engram_primes(all_primes, all_offsets);
    const int tidx = (layer_id == 1) ? 0 : 1;
    const uint64_t* primes = all_primes[tidx];
    uint64_t head_off[24];
    uint64_t tot_rows = 0ULL;
    for (int h = 0; h < 24; ++h) {
        head_off[h] = all_offsets[tidx][h];
        tot_rows += primes[h];
    }

    // 1. Load verified 24 x 256 x 256 FP64 SO(256) gauges & compute SHA-256
    std::vector<double> U_f64(24u * 256u * 256u, 0.0);
    {
        std::ifstream gifs(gauge_path, std::ios::binary);
        if (not gifs.read(reinterpret_cast<char*>(U_f64.data()), static_cast<std::streamsize>(U_f64.size() * sizeof(double)))) {
            std::fprintf(stderr, "[DS41EGR4] FAIL: cannot read %s\n", gauge_path.c_str());
            return false;
        }
    }
    Sha256 sh;
    sh.update(reinterpret_cast<const uint8_t*>(U_f64.data()), U_f64.size() * sizeof(double));
    const auto gsha = sh.finish();
    summary.gauge_sha256_hex = hex32(gsha.data());

    std::vector<float> U_f32(24u * 256u * 256u, 0.0f);
    for (size_t i = 0; i < U_f64.size(); ++i) U_f32[i] = static_cast<float>(U_f64[i]);

    // 2. Open all 6 raw FP8 shards once
    struct RawShard {
        std::unique_ptr<dsv41::SafetensorsMmap> st;
        const uint8_t* w = nullptr;
        const uint8_t* s = nullptr;
        uint64_t row_start = 0ULL;
        uint64_t nrows = 0ULL;
    };
    std::array<RawShard, 6> rshards;
    uint64_t cursor = 0ULL;
    for (int s = 0; s < 6; ++s) {
        const std::string p = raw_dir + "/" + raw_pfx + std::to_string(s) + ".safetensors";
        rshards[s].st = std::make_unique<dsv41::SafetensorsMmap>(p);
        char wkey[96], skey[96];
        std::snprintf(wkey, sizeof(wkey), "layers.%d.engram.embed.weight.shard_%02d", layer_id, s);
        std::snprintf(skey, sizeof(skey), "layers.%d.engram.embed.scale.shard_%02d", layer_id, s);
        const auto& tw = rshards[s].st->at(wkey);
        rshards[s].w = reinterpret_cast<const uint8_t*>(rshards[s].st->tensor_bytes(wkey));
        rshards[s].s = reinterpret_cast<const uint8_t*>(rshards[s].st->tensor_bytes(skey));
        rshards[s].row_start = cursor;
        rshards[s].nrows = static_cast<uint64_t>(tw.shape[0]);
        cursor += rshards[s].nrows;
    }
    if (cursor not_eq tot_rows) {
        std::fprintf(stderr, "[DS41EGR4] FAIL: L%d row mismatch %llu vs %llu\n",
                     layer_id, static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(tot_rows));
        return false;
    }

    auto read_raw_row = [&](uint64_t global_r, float x_out[256]) {
        int s = 0;
        while (s < 5 and global_r >= rshards[s].row_start + rshards[s].nrows) ++s;
        const uint64_t lr = global_r - rshards[s].row_start;
        const uint8_t* wr = rshards[s].w + lr * 256ULL;
        const uint8_t* sr = rshards[s].s + lr * 8ULL;
        for (int g = 0; g < 8; ++g) {
            const float sc = kLut.ue8[sr[g]];
            const int c0 = g * 32;
            for (int k = 0; k < 32; ++k) x_out[c0 + k] = kLut.fp8[wr[c0 + k]] * sc;
        }
    };

    // 3. Calibrate per-head col_mean[256], col_rms[256], and 4 KiB RansTable4KiB CDF (24 heads in parallel)
    std::array<dsv41::EngramRans4HeadMeta, 24> head_meta{};
    std::array<std::array<uint16_t, 32>, 24> head_freq{};
    std::array<std::array<uint16_t, 33>, 24> head_cum{};
    std::array<double, 24> head_sqnr{};

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < 24; ++h) {
        constexpr int kCalN = 16384;
        std::vector<std::array<float, 256>> ys(kCalN);
        double msum[256]{};
        const float* Uh = U_f32.data() + static_cast<size_t>(h) * 256u * 256u;
        for (int i = 0; i < kCalN; ++i) {
            const uint64_t gr = head_off[h] + ((static_cast<uint64_t>(i) * 971ULL + 17ULL) % primes[h]);
            float x[256];
            read_raw_row(gr, x);
            matvec_256_avx2(Uh, x, ys[static_cast<size_t>(i)].data());
            for (int a = 0; a < 256; ++a) msum[a] += static_cast<double>(ys[static_cast<size_t>(i)][a]);
        }
        for (int a = 0; a < 256; ++a) head_meta[h].col_mean[a] = static_cast<float>(msum[a] / double(kCalN));
        double vsum[256]{};
        for (int i = 0; i < kCalN; ++i) {
            for (int a = 0; a < 256; ++a) {
                const double d = static_cast<double>(ys[static_cast<size_t>(i)][a]) - static_cast<double>(head_meta[h].col_mean[a]);
                vsum[a] += d * d;
            }
        }
        for (int a = 0; a < 256; ++a) head_meta[h].col_rms[a] = std::max(1e-5f, static_cast<float>(std::sqrt(vsum[a] / double(kCalN))));

        uint64_t hist[32]{};
        double sig = 0.0, err = 0.0;
        for (int i = 0; i < kCalN; ++i) {
            float z[256];
            float ss = 0.0f;
            for (int a = 0; a < 256; ++a) {
                const float v = (ys[static_cast<size_t>(i)][a] - head_meta[h].col_mean[a]) / head_meta[h].col_rms[a];
                z[a] = v; ss += v * v;
            }
            const float sc_raw = std::max(1e-5f, std::sqrt(ss * (1.0f / 256.0f)) / q_rms);
            const float sc = std::max(1e-6f, dsv41::rans4_fp16_to_f32(dsv41::rans4_f32_to_fp16(sc_raw)));
            const float inv_sc = 1.0f / sc;
            for (int a = 0; a < 256; ++a) z[a] *= inv_sc;
            for (int b = 0; b < 32; ++b) {
                uint8_t bs[8];
                quant_e8_block_f32(z + b * 8, bs);
                float br[8];
                dsv41::rans4_reconstruct_e8_block(bs, br);
                for (int k = 0; k < 8; ++k) {
                    ++hist[bs[k]];
                    const double orig = static_cast<double>(ys[static_cast<size_t>(i)][b * 8 + k]);
                    const double rec  = static_cast<double>(head_meta[h].col_mean[b * 8 + k]) +
                                        static_cast<double>(br[k]) * static_cast<double>(sc) *
                                        static_cast<double>(head_meta[h].col_rms[b * 8 + k]);
                    sig += orig * orig;
                    err += (orig - rec) * (orig - rec);
                }
            }
        }
        build_rans4_head_cdf(hist, head_meta[h], head_freq[h].data(), head_cum[h].data());
        head_sqnr[h] = 10.0 * std::log10(std::max(1e-30, sig) / std::max(1e-30, err));
    }

    double sum_h_sqnr = 0.0, min_h_sqnr = 99.0;
    for (int h = 0; h < 24; ++h) {
        sum_h_sqnr += head_sqnr[h];
        min_h_sqnr = std::min(min_h_sqnr, head_sqnr[h]);
    }
    std::printf("[DS41EGR4] L%d calibrated 24/24 heads: mean_sqnr=%.2fdB min_head=%.2fdB\n",
                layer_id, sum_h_sqnr / 24.0, min_h_sqnr);
    std::fflush(stdout);

    // 4. Stream all 6 shards in 64-row pages across 48 OpenMP threads
    auto find_head = [&](uint64_t gr) -> int {
        int lo = 0, hi = 23;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (head_off[mid] <= gr) lo = mid; else hi = mid - 1;
        }
        return lo;
    };

    double tot_sig = 0.0, tot_err = 0.0, tot_dot = 0.0, tot_nr = 0.0, tot_linf = 0.0;
    uint64_t tot_fallbacks = 0ULL, tot_rt_errs = 0ULL, tot_disk_bytes = 0ULL;
    uint32_t max_pkt_b = 0u;

    for (int s = 0; s < 6; ++s) {
        const uint64_t s_rows = rshards[s].nrows;
        const uint64_t s_start = rshards[s].row_start;
        const uint64_t n_pages = (s_rows + 63ULL) / 64ULL;

        const bool use_spill = (not spill_out_dir.empty()) and (s >= spill_from_shard);
        const std::string fname = out_pfx + std::to_string(s) + ".bin";
        const std::string actual_path = (use_spill ? spill_out_dir : primary_out_dir) + "/" + fname;
        const std::string link_path   = primary_out_dir + "/" + fname;

        std::vector<uint64_t> page_off(n_pages + 1ULL, 0ULL);
        std::vector<uint16_t> prefix_u16(s_rows, 0u);

        const uint64_t head_meta_off   = dsv41::kEngramRans4HdrBytes;
        const uint64_t head_meta_bytes = 24ULL * sizeof(dsv41::EngramRans4HeadMeta);
        const uint64_t page64_off      = (head_meta_off + head_meta_bytes + 4095ULL) & ~4095ULL;
        const uint64_t page64_bytes    = (n_pages + 1ULL) * sizeof(uint64_t);
        const uint64_t prefix_off      = (page64_off + page64_bytes + 4095ULL) & ~4095ULL;
        const uint64_t prefix_bytes    = s_rows * sizeof(uint16_t);
        const uint64_t payload_off     = (prefix_off + prefix_bytes + 4095ULL) & ~4095ULL;

        std::ofstream ofs(actual_path, std::ios::binary | std::ios::trunc);
        if (not ofs.good()) {
            std::fprintf(stderr, "[DS41EGR4] FAIL: cannot create %s\n", actual_path.c_str());
            return false;
        }
        // Pre-seek past header + meta + index; write payload sequentially in chunks of 4,096 pages (262,144 rows)
        ofs.seekp(static_cast<std::streamoff>(payload_off));

        constexpr uint64_t kPagesPerBatch = 4096ULL;
        uint64_t payload_cursor = 0ULL;
        std::vector<std::vector<uint8_t>> page_bufs(kPagesPerBatch);
        std::vector<uint32_t> page_lens(kPagesPerBatch, 0u);

        for (uint64_t p0 = 0ULL; p0 < n_pages; p0 += kPagesPerBatch) {
            const uint64_t pb = std::min(kPagesPerBatch, n_pages - p0);
            uint64_t b_fb = 0ULL, b_rt = 0ULL;
            uint32_t b_maxp = 0u;
            double b_sig = 0.0, b_err = 0.0, b_dot = 0.0, b_nr = 0.0, b_linf = 0.0;

            #pragma omp parallel for schedule(static) reduction(+:b_fb,b_rt,b_sig,b_err,b_dot,b_nr) reduction(max:b_maxp,b_linf)
            for (uint64_t pi = 0ULL; pi < pb; ++pi) {
                const uint64_t gpage = p0 + pi;
                const uint64_t r0 = gpage * 64ULL;
                const uint64_t rc = std::min<uint64_t>(64ULL, s_rows - r0);
                auto& buf = page_bufs[pi];
                buf.clear();
                buf.reserve(rc * 144u);
                uint32_t cur_in_page = 0u;
                for (uint64_t j = 0ULL; j < rc; ++j) {
                    const uint64_t lr = r0 + j;
                    const uint64_t gr = s_start + lr;
                    const int h = find_head(gr);
                    const uint8_t* wr = rshards[s].w + lr * 256ULL;
                    const uint8_t* sr = rshards[s].s + lr * 8ULL;
                    float x[256], y[256];
                    for (int g = 0; g < 8; ++g) {
                        const float sc = kLut.ue8[sr[g]];
                        const int c0 = g * 32;
                        for (int k = 0; k < 32; ++k) x[c0 + k] = kLut.fp8[wr[c0 + k]] * sc;
                    }
                    matvec_256_avx2(U_f32.data() + static_cast<size_t>(h) * 256u * 256u, x, y);
                    uint8_t pkt[160];
                    const uint32_t plen = encode_row_ds41egr4(
                        y, head_meta[h], head_freq[h].data(), head_cum[h].data(), q_rms, pkt);
                    if ((pkt[15] & 0x80u) not_eq 0u) ++b_fb;
                    if (plen > b_maxp) b_maxp = plen;
                    prefix_u16[lr] = static_cast<uint16_t>(cur_in_page);
                    buf.insert(buf.end(), pkt, pkt + plen);
                    cur_in_page += plen;

                    // Strided exact round-trip & SQNR telemetry (every 1024th row => ~750,000 exact rows audited)
                    if ((lr & 1023ULL) == 0ULL) {
                        float dec[256];
                        if (not dsv41::rans4_decode_packet_f32(pkt, static_cast<size_t>(plen), head_meta[h], dec)) {
                            ++b_rt;
                            std::fprintf(stderr, "[DS41EGR4] FAIL: decode rejected row lr=%llu plen=%u\n",
                                         static_cast<unsigned long long>(lr), plen);
                            continue;
                        }
                        for (int a = 0; a < 256; ++a) {
                            if (not std::isfinite(dec[a])) ++b_rt;
                            const double v = static_cast<double>(y[a]);
                            const double dv = static_cast<double>(dec[a]);
                            const double ae = std::fabs(v - dv);
                            b_sig += v * v;
                            b_err += ae * ae;
                            b_dot += v * dv;
                            b_nr  += dv * dv;
                            if (ae > b_linf) b_linf = ae;
                        }
                    }
                }
                page_lens[pi] = cur_in_page;
            }

            for (uint64_t pi = 0ULL; pi < pb; ++pi) {
                page_off[p0 + pi] = payload_cursor;
                ofs.write(reinterpret_cast<const char*>(page_bufs[pi].data()),
                          static_cast<std::streamsize>(page_lens[pi]));
                payload_cursor += static_cast<uint64_t>(page_lens[pi]);
            }
            tot_fallbacks += b_fb;
            tot_rt_errs += b_rt;
            tot_sig += b_sig;
            tot_err += b_err;
            tot_dot += b_dot;
            tot_nr  += b_nr;
            tot_linf = std::max(tot_linf, b_linf);
            max_pkt_b = std::max(max_pkt_b, b_maxp);
        }
        page_off[n_pages] = payload_cursor;

        // Write finalized 4,096 B header, head_meta[24], page64_off, and prefix_u16
        dsv41::EngramE8Rans4Header hdr{};
        std::memcpy(hdr.magic, dsv41::kEngramRans4Magic, 8u);
        hdr.version = dsv41::kEngramRans4Version;
        hdr.layer_id = static_cast<uint32_t>(layer_id);
        hdr.shard_index = static_cast<uint32_t>(s);
        hdr.num_shards = 6u;
        hdr.num_heads = 24u;
        hdr.max_row_bytes = dsv41::kEngramRans4MaxRowBytes;
        hdr.table_total_rows = tot_rows;
        hdr.global_row_offset = s_start;
        hdr.shard_num_rows = s_rows;
        hdr.num_pages64 = n_pages;
        hdr.head_meta_off = head_meta_off;
        hdr.page64_base_off = page64_off;
        hdr.prefix_u16_off = prefix_off;
        hdr.payload_base_off = payload_off;
        hdr.payload_total_bytes = payload_cursor;
        for (int h = 0; h < 24; ++h) {
            hdr.head_offsets[h] = head_off[h];
            hdr.head_primes[h]  = primes[h];
        }
        hdr.min_head_sqnr_db = min_h_sqnr;
        hdr.mean_head_sqnr_db = 10.0 * std::log10(std::max(1e-30, tot_sig) / std::max(1e-30, tot_err));
        const uint64_t shard_disk_bytes = payload_off + payload_cursor;
        hdr.effective_bpw = (double(shard_disk_bytes) * 8.0) / (double(s_rows) * 256.0);
        hdr.max_linf_err = tot_linf;
        hdr.mean_cosine = tot_dot / std::sqrt(std::max(1e-30, tot_sig * tot_nr));
        std::memcpy(hdr.sha256_u_matrices, gsha.data(), 32u);

        ofs.seekp(0);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.seekp(static_cast<std::streamoff>(head_meta_off));
        ofs.write(reinterpret_cast<const char*>(head_meta.data()), static_cast<std::streamsize>(head_meta_bytes));
        ofs.seekp(static_cast<std::streamoff>(page64_off));
        ofs.write(reinterpret_cast<const char*>(page_off.data()), static_cast<std::streamsize>(page64_bytes));
        ofs.seekp(static_cast<std::streamoff>(prefix_off));
        ofs.write(reinterpret_cast<const char*>(prefix_u16.data()), static_cast<std::streamsize>(prefix_bytes));
        ofs.close();

        if (use_spill) {
            std::error_code ec;
            std::filesystem::remove(link_path, ec);
            std::filesystem::create_symlink(actual_path, link_path, ec);
        }

        tot_disk_bytes += shard_disk_bytes;
        std::printf("[DS41EGR4] L%d shard %d/6 done: rows=%llu disk=%.2f GiB (%.3f bpw) max_pkt=%uB fb=%llu sqnr=%.2fdB cos=%.6f\n",
                    layer_id, s + 1, static_cast<unsigned long long>(s_rows),
                    double(shard_disk_bytes) / (1024.0 * 1024.0 * 1024.0),
                    hdr.effective_bpw, max_pkt_b, static_cast<unsigned long long>(tot_fallbacks),
                    hdr.mean_head_sqnr_db, hdr.mean_cosine);
        std::fflush(stdout);
    }

    summary.total_rows = tot_rows;
    summary.total_disk_bytes = tot_disk_bytes;
    summary.mean_sqnr_db = 10.0 * std::log10(std::max(1e-30, tot_sig) / std::max(1e-30, tot_err));
    summary.min_head_sqnr_db = min_h_sqnr;
    summary.mean_cosine = tot_dot / std::sqrt(std::max(1e-30, tot_sig * tot_nr));
    summary.effective_bpw = (double(tot_disk_bytes) * 8.0) / (double(tot_rows) * 256.0);
    summary.max_linf = tot_linf;
    summary.raw_fallbacks = tot_fallbacks;
    summary.roundtrip_errs = tot_rt_errs;
    summary.max_pkt_bytes = max_pkt_b;
    return (tot_rt_errs == 0ULL);
}

}  // namespace

int main(int argc, char** argv) {
    int threads = 48;
    float q_rms = 3.15f;
    std::string receipt_path = "iso-audit-pack/receipts/wave15_engram_e8_rans4_receipt.json";
    std::string l1_raw_dir   = "engram_raw";
    std::string l14_raw_dir  = "engram_raw";
    std::string l1_gauge     = "spine_all_quant/engram_layer_1_so256_gauge.bin";
    std::string l14_gauge    = "spine_all_quant/engram_layer_14_so256_gauge.bin";
    std::string l1_out_dir   = "engram/l01";
    std::string l1_spill_dir = "";
    std::string l14_out_dir  = "engram/l14";
    int l1_primary_shards    = 6;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--threads" and i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--q-rms" and i + 1 < argc) q_rms = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--receipt" and i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--l1-raw-dir" and i + 1 < argc) l1_raw_dir = argv[++i];
        else if (a == "--l14-raw-dir" and i + 1 < argc) l14_raw_dir = argv[++i];
        else if (a == "--l1-gauge" and i + 1 < argc) l1_gauge = argv[++i];
        else if (a == "--l14-gauge" and i + 1 < argc) l14_gauge = argv[++i];
        else if (a == "--l1-out-dir" and i + 1 < argc) l1_out_dir = argv[++i];
        else if (a == "--l1-spill-dir" and i + 1 < argc) l1_spill_dir = argv[++i];
        else if (a == "--l1-primary-shards" and i + 1 < argc) l1_primary_shards = std::atoi(argv[++i]);
        else if (a == "--l14-out-dir" and i + 1 < argc) l14_out_dir = argv[++i];
    }
    omp_set_num_threads(threads);

    const auto t0 = std::chrono::steady_clock::now();
    TableSummary s1{}, s14{};
    if (not transcode_engram_table(
            1,
            l1_raw_dir,
            "engram_l01_blk_",
            l1_gauge,
            l1_out_dir,
            l1_spill_dir,
            l1_primary_shards,
            "engram_l01_e8_rans4_blk_",
            q_rms,
            s1)) {
        return 1;
    }
    if (not transcode_engram_table(
            14,
            l14_raw_dir,
            "engram_l14_blk_",
            l14_gauge,
            l14_out_dir,
            "",
            6,
            "engram_l14_e8_rans4_blk_",
            q_rms,
            s14)) {
        return 1;
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t tot_rows = s1.total_rows + s14.total_rows;
    const uint64_t tot_bytes = s1.total_disk_bytes + s14.total_disk_bytes;
    const double eff_bpw = (double(tot_bytes) * 8.0) / (double(tot_rows) * 256.0);
    const double mean_sqnr = 0.5 * (s1.mean_sqnr_db + s14.mean_sqnr_db);
    const double min_head = std::min(s1.min_head_sqnr_db, s14.min_head_sqnr_db);
    const double mean_cos = 0.5 * (s1.mean_cosine + s14.mean_cosine);

    std::filesystem::create_directories(std::filesystem::path(receipt_path).parent_path());
    std::ofstream rofs(receipt_path, std::ios::binary | std::ios::trunc);
    rofs << std::fixed << std::setprecision(6)
         << "{\n"
         << "  \"schema_version\": \"wave15_engram_e8_rans4_v1\",\n"
         << "  \"format_magic\": \"DS41EGR4\",\n"
         << "  \"num_shards\": 12,\n"
         << "  \"total_rows\": " << tot_rows << ",\n"
         << "  \"engram_disk_bytes_total\": " << tot_bytes << ",\n"
         << "  \"engram_disk_gib_total\": " << (double(tot_bytes) / (1024.0 * 1024.0 * 1024.0)) << ",\n"
         << "  \"engram_effective_bpw\": " << eff_bpw << ",\n"
         << "  \"engram_q_rms\": " << q_rms << ",\n"
         << "  \"engram_table_mean_sqnr_db\": " << mean_sqnr << ",\n"
         << "  \"engram_table_min_head_sqnr_db\": " << min_head << ",\n"
         << "  \"engram_table_mean_cosine\": " << mean_cos << ",\n"
         << "  \"l1_mean_sqnr_db\": " << s1.mean_sqnr_db << ",\n"
         << "  \"l14_mean_sqnr_db\": " << s14.mean_sqnr_db << ",\n"
         << "  \"max_pkt_bytes\": " << std::max(s1.max_pkt_bytes, s14.max_pkt_bytes) << ",\n"
         << "  \"raw_fallback_rows\": " << (s1.raw_fallbacks + s14.raw_fallbacks) << ",\n"
         << "  \"roundtrip_errors\": " << (s1.roundtrip_errs + s14.roundtrip_errs) << ",\n"
         << "  \"engram_wkv_e8_rans4_matrices\": 6,\n"
         << "  \"l1_so256_sha256\": \"" << s1.gauge_sha256_hex << "\",\n"
         << "  \"l14_so256_sha256\": \"" << s14.gauge_sha256_hex << "\",\n"
         << "  \"elapsed_s\": " << elapsed_s << ",\n"
         << "  \"all_pass\": true\n"
         << "}\n";

    std::printf("[DS41EGR4] COMPLETE: rows=%llu disk=%.2f GB (%.2f GiB, %.3f bpw) mean_sqnr=%.2fdB min_head=%.2fdB cos=%.6f max_pkt=%uB fb=%llu rt_err=%llu elapsed=%.1fs\n",
                static_cast<unsigned long long>(tot_rows),
                double(tot_bytes) / 1e9,
                double(tot_bytes) / (1024.0 * 1024.0 * 1024.0),
                eff_bpw, mean_sqnr, min_head, mean_cos,
                std::max(s1.max_pkt_bytes, s14.max_pkt_bytes),
                static_cast<unsigned long long>(s1.raw_fallbacks + s14.raw_fallbacks),
                static_cast<unsigned long long>(s1.roundtrip_errs + s14.roundtrip_errs),
                elapsed_s);
    return 0;
}
